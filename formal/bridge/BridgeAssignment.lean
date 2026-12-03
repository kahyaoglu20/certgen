import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Algebra.Order.Rearrangement
import Mathlib.Data.Fintype.Perm
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Abel
import Mathlib.Tactic.NormNum

/-!
# Assignments under maps of the generated sample (Propositions 2 and 3)

The plug-in distance between two samples of `n` points is the cost of an
optimal assignment, `n D²(X, Y) = min_σ Σᵢ ‖xᵢ - y_σ(i)‖²`. This file works
in an arbitrary real inner product space `E` (the paper's `ℝ^p` is
`EuclideanSpace ℝ (Fin p)`).

* **Proposition 2** (`cost_aff`, `isOptimal_aff_iff`, `mincost_aff`): for
  the scalar-affine map `T y = c + v + λ (y - c)` the cost of every
  assignment between `X` and `T Y` is `λ` times its cost between `X` and
  `Y` plus a term that does not depend on the assignment. For `λ > 0` the
  optimal assignments coincide, and for `λ ≥ 0` the minimum transforms by
  the same affine map. (`BridgeAffine.lean` proves the same identity in
  coordinates of `ℝ^d`.)

* **Proposition 3** (`preservesOptimal_iff`): in a space in which no single
  vector spans (dimension at least two), a map `T` sends every optimal
  assignment between `X` and `Y` to an optimal assignment between `X` and
  `T Y`, for all samples of every size, if and only if `T y = t + λ y` with
  `λ ≥ 0`. The condition on samples of size two alone already forces this
  form (`scalarAffine_of_preservesOptimalAt_two`), so every other map fails
  at the smallest sample size.

* **Dimension one** (`preservesOptimal_of_monotone`, `cube_*`): on the real
  line every non-decreasing map preserves every optimal assignment, for all
  samples of every size; `y ↦ y³` is such a map, it is not scalar-affine,
  and its assignment costs are not an affine image of the costs before it.
  So the characterisation needs dimension two.

The statements of the paper proved here are indexed, and their axioms
pinned, in `BridgePaper.lean`.
-/

open Finset
open scoped InnerProductSpace

namespace CertgenBridge
namespace Assignment

variable {E : Type*} [NormedAddCommGroup E]

/-! ## Costs and optimal assignments -/

/-- The cost of the assignment `σ` between samples `x` and `y` of `n` points:
`n` times the squared plug-in distance when `σ` is optimal. -/
def cost {n : ℕ} (x y : Fin n → E) (σ : Equiv.Perm (Fin n)) : ℝ :=
  ∑ i, ‖x i - y (σ i)‖ ^ 2

/-- `σ` is an optimal assignment between `x` and `y`. -/
def IsOptimal {n : ℕ} (x y : Fin n → E) (σ : Equiv.Perm (Fin n)) : Prop :=
  ∀ τ : Equiv.Perm (Fin n), cost x y σ ≤ cost x y τ

/-- The optimal assignment cost, `n D²(X, Y)`. -/
noncomputable def mincost {n : ℕ} (x y : Fin n → E) : ℝ :=
  Finset.univ.inf' Finset.univ_nonempty (cost x y)

/-- `T` preserves the optimal assignments of samples of size `n`: every
optimal assignment between `x` and `y` is optimal between `x` and `T y`. -/
def PreservesOptimalAt (T : E → E) (n : ℕ) : Prop :=
  ∀ (x y : Fin n → E) (σ : Equiv.Perm (Fin n)),
    IsOptimal x y σ → IsOptimal x (fun i => T (y i)) σ

/-- `T` preserves the optimal assignments of samples of every size. -/
def PreservesOptimal (T : E → E) : Prop := ∀ n, PreservesOptimalAt T n

theorem exists_isOptimal {n : ℕ} (x y : Fin n → E) : ∃ σ, IsOptimal x y σ := by
  obtain ⟨σ, -, h⟩ := Finset.exists_min_image (Finset.univ : Finset (Equiv.Perm (Fin n)))
    (cost x y) Finset.univ_nonempty
  exact ⟨σ, fun τ => h τ (Finset.mem_univ τ)⟩

theorem mincost_le {n : ℕ} (x y : Fin n → E) (σ : Equiv.Perm (Fin n)) :
    mincost x y ≤ cost x y σ :=
  Finset.inf'_le _ (Finset.mem_univ σ)

theorem mincost_eq_of_isOptimal {n : ℕ} {x y : Fin n → E} {σ : Equiv.Perm (Fin n)}
    (h : IsOptimal x y σ) : mincost x y = cost x y σ :=
  le_antisymm (mincost_le x y σ) (Finset.le_inf' _ _ (fun τ _ => h τ))

theorem cost_nonneg {n : ℕ} (x y : Fin n → E) (σ : Equiv.Perm (Fin n)) :
    0 ≤ cost x y σ :=
  Finset.sum_nonneg (fun _ _ => sq_nonneg _)

theorem mincost_nonneg {n : ℕ} (x y : Fin n → E) : 0 ≤ mincost x y := by
  obtain ⟨σ, hσ⟩ := exists_isOptimal x y
  rw [mincost_eq_of_isOptimal hσ]
  exact cost_nonneg x y σ

/-! ## Samples of size two -/

theorem perm_two (τ : Equiv.Perm (Fin 2)) : τ = 1 ∨ τ = Equiv.swap 0 1 := by
  revert τ
  decide

theorem cost_two_one (x y : Fin 2 → E) :
    cost x y 1 = ‖x 0 - y 0‖ ^ 2 + ‖x 1 - y 1‖ ^ 2 := by
  unfold cost
  rw [Fin.sum_univ_two]
  rfl

theorem cost_two_swap (x y : Fin 2 → E) :
    cost x y (Equiv.swap 0 1) = ‖x 0 - y 1‖ ^ 2 + ‖x 1 - y 0‖ ^ 2 := by
  unfold cost
  rw [Fin.sum_univ_two, Equiv.swap_apply_left, Equiv.swap_apply_right]

/-! ## Proposition 2 in an inner product space -/

variable [InnerProductSpace ℝ E]

/-- `T y = t + λ y` for some `t` and some `λ ≥ 0`. -/
def IsScalarAffine (T : E → E) : Prop :=
  ∃ (t : E) (l : ℝ), 0 ≤ l ∧ ∀ y, T y = t + l • y


/-- The scalar-affine map `T y = c + v + λ (y - c)`. -/
def aff (c v : E) (l : ℝ) (y : E) : E := c + v + l • (y - c)

/-- The part of the transformed cost carried by a reference point. -/
def bx (c v : E) (l : ℝ) (x : E) : ℝ :=
  (1 - l) * ‖x - c‖ ^ 2 + ‖v‖ ^ 2 - 2 * ⟪v, x - c⟫_ℝ

/-- The part of the transformed cost carried by a generated point. -/
def cy (c v : E) (l : ℝ) (y : E) : ℝ :=
  l * (l - 1) * ‖y - c‖ ^ 2 + 2 * l * ⟪v, y - c⟫_ℝ

/-- The part of the transformed cost that does not depend on the assignment. -/
def affK {n : ℕ} (x y : Fin n → E) (c v : E) (l : ℝ) : ℝ :=
  (∑ i, bx c v l (x i)) + ∑ j, cy c v l (y j)

/-- The pointwise identity: `‖x - T y‖² = λ ‖x - y‖² + b(x) + c(y)`. -/
theorem sq_aff (c v : E) (l : ℝ) (x y : E) :
    ‖x - aff c v l y‖ ^ 2 = l * ‖x - y‖ ^ 2 + (bx c v l x + cy c v l y) := by
  have h1 : x - aff c v l y = (x - c) - v - l • (y - c) := by
    unfold aff; abel
  have h2 : x - y = (x - c) - (y - c) := by abel
  have h3 : y - c = y - c := rfl
  unfold bx cy
  rw [h1, h2]
  generalize x - c = a
  generalize y - c = b
  rw [← real_inner_self_eq_norm_sq, ← real_inner_self_eq_norm_sq,
    ← real_inner_self_eq_norm_sq, ← real_inner_self_eq_norm_sq,
    ← real_inner_self_eq_norm_sq]
  simp only [inner_sub_left, inner_sub_right, real_inner_smul_left, real_inner_smul_right]
  rw [real_inner_comm a v, real_inner_comm b v, real_inner_comm b a]
  ring

/-- **Proposition 2, the identity.** The cost of every assignment between
`x` and `T y` is `λ` times its cost between `x` and `y`, plus a term that
does not depend on the assignment. -/
theorem cost_aff {n : ℕ} (x y : Fin n → E) (c v : E) (l : ℝ) (σ : Equiv.Perm (Fin n)) :
    cost x (fun i => aff c v l (y i)) σ = l * cost x y σ + affK x y c v l := by
  unfold cost affK
  simp only [sq_aff, Finset.sum_add_distrib, ← Finset.mul_sum]
  have h : ∑ i, cy c v l (y (σ i)) = ∑ j, cy c v l (y j) :=
    Equiv.sum_comp σ (fun j => cy c v l (y j))
  rw [h]

/-- For `λ ≥ 0` the map preserves the order of assignment costs. -/
theorem cost_aff_mono {n : ℕ} {l : ℝ} (hl : 0 ≤ l) (x y : Fin n → E) (c v : E)
    {σ τ : Equiv.Perm (Fin n)} (h : cost x y σ ≤ cost x y τ) :
    cost x (fun i => aff c v l (y i)) σ ≤ cost x (fun i => aff c v l (y i)) τ := by
  rw [cost_aff, cost_aff]
  have := mul_le_mul_of_nonneg_left h hl
  linarith

/-- For `λ > 0` the map preserves and reflects the order of assignment costs. -/
theorem cost_aff_le_iff {n : ℕ} {l : ℝ} (hl : 0 < l) (x y : Fin n → E) (c v : E)
    (σ τ : Equiv.Perm (Fin n)) :
    cost x (fun i => aff c v l (y i)) σ ≤ cost x (fun i => aff c v l (y i)) τ
      ↔ cost x y σ ≤ cost x y τ := by
  rw [cost_aff, cost_aff]
  constructor
  · intro h
    exact le_of_mul_le_mul_left (by linarith) hl
  · intro h
    have := mul_le_mul_of_nonneg_left h hl.le
    linarith

/-- **Proposition 2, the assignments.** For `λ > 0` the optimal assignments
between `x` and `T y` are exactly those between `x` and `y`. -/
theorem isOptimal_aff_iff {n : ℕ} {l : ℝ} (hl : 0 < l) (x y : Fin n → E) (c v : E)
    (σ : Equiv.Perm (Fin n)) :
    IsOptimal x (fun i => aff c v l (y i)) σ ↔ IsOptimal x y σ :=
  ⟨fun h τ => (cost_aff_le_iff hl x y c v σ τ).mp (h τ),
   fun h τ => (cost_aff_le_iff hl x y c v σ τ).mpr (h τ)⟩

/-- **Proposition 2, the minimum.** For `λ ≥ 0`,
`n D²(X, T Y) = λ n D²(X, Y) + K(X, Y)`. -/
theorem mincost_aff {n : ℕ} {l : ℝ} (hl : 0 ≤ l) (x y : Fin n → E) (c v : E) :
    mincost x (fun i => aff c v l (y i)) = l * mincost x y + affK x y c v l := by
  obtain ⟨σ, hσ⟩ := exists_isOptimal x y
  have hT : IsOptimal x (fun i => aff c v l (y i)) σ := fun τ => cost_aff_mono hl x y c v (hσ τ)
  rw [mincost_eq_of_isOptimal hT, mincost_eq_of_isOptimal hσ, cost_aff]

/-- The squared distance between transformed points scales by `λ²`. -/
theorem aff_sub_aff (c v : E) (l : ℝ) (y y' : E) :
    aff c v l y - aff c v l y' = l • (y - y') := by
  unfold aff
  rw [smul_sub, smul_sub, smul_sub]
  abel

/-- **The floor of the transformed law.** Both samples transformed:
`n D²(T Y, T Y') = λ² n D²(Y, Y')` for every `λ`. -/
theorem cost_aff_both {n : ℕ} (y y' : Fin n → E) (c v : E) (l : ℝ) (σ : Equiv.Perm (Fin n)) :
    cost (fun i => aff c v l (y i)) (fun i => aff c v l (y' i)) σ = l ^ 2 * cost y y' σ := by
  unfold cost
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [aff_sub_aff, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]

theorem mincost_aff_both {n : ℕ} (y y' : Fin n → E) (c v : E) (l : ℝ) :
    mincost (fun i => aff c v l (y i)) (fun i => aff c v l (y' i)) = l ^ 2 * mincost y y' := by
  obtain ⟨σ, hσ⟩ := exists_isOptimal y y'
  have hT : IsOptimal (fun i => aff c v l (y i)) (fun i => aff c v l (y' i)) σ := by
    intro τ
    rw [cost_aff_both, cost_aff_both]
    exact mul_le_mul_of_nonneg_left (hσ τ) (sq_nonneg l)
  rw [mincost_eq_of_isOptimal hT, mincost_eq_of_isOptimal hσ, cost_aff_both]

/-! ## Proposition 3: the "if" direction -/

theorem aff_zero_eq (t : E) (l : ℝ) (y : E) : aff 0 t l y = t + l • y := by
  unfold aff
  simp

/-- Every map `y ↦ t + λ y` with `λ ≥ 0` preserves the optimal assignments of
samples of every size. -/
theorem preservesOptimal_of_scalarAffine {T : E → E} (hT : IsScalarAffine T) :
    PreservesOptimal T := by
  obtain ⟨t, l, hl, hTy⟩ := hT
  intro n x y σ hσ τ
  have e : (fun i => T (y i)) = (fun i => aff 0 t l (y i)) := by
    funext i
    rw [hTy, aff_zero_eq]
  rw [e]
  exact cost_aff_mono hl x y 0 t (hσ τ)

/-! ## Proposition 3: samples of size two -/

/-- The swapped assignment costs `2 ⟨x₀ - x₁, y₀ - y₁⟩` more than the identity. -/
theorem cost_two_swap_sub (x y : Fin 2 → E) :
    cost x y (Equiv.swap 0 1) - cost x y 1 = 2 * ⟪x 0 - x 1, y 0 - y 1⟫_ℝ := by
  rw [cost_two_swap, cost_two_one]
  rw [← real_inner_self_eq_norm_sq, ← real_inner_self_eq_norm_sq,
    ← real_inner_self_eq_norm_sq, ← real_inner_self_eq_norm_sq]
  simp only [inner_sub_left, inner_sub_right]
  rw [real_inner_comm (x 0) (y 0), real_inner_comm (x 0) (y 1), real_inner_comm (x 1) (y 0),
    real_inner_comm (x 1) (y 1)]
  ring

/-- For samples of size two the identity is optimal exactly when
`⟨x₀ - x₁, y₀ - y₁⟩ ≥ 0`. -/
theorem isOptimal_two_iff (x y : Fin 2 → E) :
    IsOptimal x y 1 ↔ 0 ≤ ⟪x 0 - x 1, y 0 - y 1⟫_ℝ := by
  have h := cost_two_swap_sub x y
  constructor
  · intro hopt
    have := hopt (Equiv.swap 0 1)
    linarith
  · intro hin τ
    rcases perm_two τ with rfl | rfl
    · exact le_refl _
    · linarith

/-- If `⟨u, w⟩ ≥ 0` forces `⟨u, z⟩ ≥ 0` for every `u`, then `z` is a
non-negative multiple of `w`. -/
theorem cone_of_inner (w z : E) (h : ∀ u : E, 0 ≤ ⟪u, w⟫_ℝ → 0 ≤ ⟪u, z⟫_ℝ) :
    ∃ c : ℝ, 0 ≤ c ∧ z = c • w := by
  by_cases hw : w = 0
  · refine ⟨0, le_refl _, ?_⟩
    have h1 := h (-z) (by rw [hw, inner_zero_right])
    rw [inner_neg_left, real_inner_self_eq_norm_sq] at h1
    have h2 : ‖z‖ ^ 2 = 0 := le_antisymm (by linarith) (sq_nonneg _)
    have h3 : z = 0 := by
      have := pow_eq_zero_iff (n := 2) (by norm_num) |>.mp h2
      exact norm_eq_zero.mp this
    rw [h3, zero_smul]
  · have hw2 : 0 < ‖w‖ ^ 2 := by
      have := norm_pos_iff.mpr hw
      positivity
    set c := ⟪z, w⟫_ℝ / ‖w‖ ^ 2 with hc
    set zp := z - c • w with hzp
    have hzpw : ⟪zp, w⟫_ℝ = 0 := by
      rw [hzp, inner_sub_left, real_inner_smul_left, real_inner_self_eq_norm_sq, hc]
      field_simp
    -- u = -zp is orthogonal to w, so ⟨-zp, z⟩ ≥ 0, which forces zp = 0
    have h1 := h (-zp) (by rw [inner_neg_left, hzpw, neg_zero])
    have hz : z = zp + c • w := by rw [hzp]; abel
    have h1' : 0 ≤ -‖zp‖ ^ 2 := by
      rw [inner_neg_left] at h1
      have e : ⟪zp, z⟫_ℝ = ‖zp‖ ^ 2 := by
        conv_lhs => rw [hz]
        rw [inner_add_right, real_inner_smul_right, hzpw, mul_zero, add_zero,
          real_inner_self_eq_norm_sq]
      linarith
    have hzp0 : zp = 0 := by
      have h2 : ‖zp‖ ^ 2 = 0 := le_antisymm (by linarith) (sq_nonneg _)
      exact norm_eq_zero.mp (pow_eq_zero_iff (n := 2) (by norm_num) |>.mp h2)
    -- u = w gives c ≥ 0
    have h2 := h w (by rw [real_inner_self_eq_norm_sq]; positivity)
    have hzw : ⟪w, z⟫_ℝ = c * ‖w‖ ^ 2 := by
      rw [real_inner_comm, hc]
      field_simp
    refine ⟨c, ?_, ?_⟩
    · rw [hzw] at h2
      exact nonneg_of_mul_nonneg_left h2 hw2
    · rw [hz, hzp0, zero_add]

/-- From samples of size two: every difference `T y₀ - T y₁` is a
non-negative multiple of `y₀ - y₁`. -/
theorem sub_eq_smul_of_preservesOptimalAt_two {T : E → E} (hT : PreservesOptimalAt T 2)
    (y₀ y₁ : E) : ∃ c : ℝ, 0 ≤ c ∧ T y₀ - T y₁ = c • (y₀ - y₁) := by
  apply cone_of_inner
  intro u hu
  let x : Fin 2 → E := ![u, 0]
  let y : Fin 2 → E := ![y₀, y₁]
  have hx : x 0 - x 1 = u := by simp [x]
  have hopt : IsOptimal x y 1 := by
    rw [isOptimal_two_iff, hx]
    simpa [y] using hu
  have h2 := (isOptimal_two_iff x (fun i => T (y i))).mp (hT x y 1 hopt)
  rw [hx] at h2
  simpa [y] using h2

/-- Two vectors, the second outside the span of the first (non-zero), are
linearly independent. -/
theorem coeffs_zero {y z : E} (hy : y ≠ 0) (hz : z ∉ Submodule.span ℝ {y}) {a b : ℝ}
    (h : a • y + b • z = 0) : a = 0 ∧ b = 0 := by
  have hb : b = 0 := by
    by_contra hb
    apply hz
    rw [Submodule.mem_span_singleton]
    refine ⟨-(a / b), ?_⟩
    have : b • z = -(a • y) := eq_neg_of_add_eq_zero_right h
    calc -(a / b) • y = b⁻¹ • -(a • y) := by
          rw [smul_neg, smul_smul, neg_smul, div_eq_inv_mul]
      _ = b⁻¹ • (b • z) := by rw [this]
      _ = z := by rw [smul_smul, inv_mul_cancel₀ hb, one_smul]
  refine ⟨?_, hb⟩
  rw [hb, zero_smul, add_zero] at h
  rcases smul_eq_zero.mp h with ha | ha
  · exact ha
  · exact absurd ha hy

/-- **Proposition 3, "only if", from samples of size two.** In a space in
which no single vector spans, a map that preserves the optimal assignments of
samples of size two is `y ↦ t + λ y` with `λ ≥ 0`. -/
theorem scalarAffine_of_preservesOptimalAt_two
    (hdim : ∀ y : E, ∃ z : E, z ∉ Submodule.span ℝ {y}) {T : E → E}
    (hT : PreservesOptimalAt T 2) : IsScalarAffine T := by
  classical
  have hpair := sub_eq_smul_of_preservesOptimalAt_two hT
  -- α y: the factor of T y - T 0 along y
  have hα : ∀ y : E, ∃ c : ℝ, 0 ≤ c ∧ T y - T 0 = c • y := by
    intro y
    obtain ⟨c, hc, h⟩ := hpair y 0
    exact ⟨c, hc, by rw [h, sub_zero]⟩
  choose α hα0 hαy using hα
  -- α is the same at two independent vectors
  have hind : ∀ y y' : E, y ≠ 0 → y' ∉ Submodule.span ℝ {y} → α y = α y' := by
    intro y y' hy hy'
    obtain ⟨c, -, hc⟩ := hpair y y'
    have e1 : T y - T y' = α y • y - α y' • y' := by
      rw [← hαy y, ← hαy y']; abel
    have e3 : α y • y - α y' • y' = c • y - c • y' := by rw [← e1, hc, smul_sub]
    have e2 : (α y - c) • y + (c - α y') • y' = 0 := by
      calc (α y - c) • y + (c - α y') • y'
          = (α y • y - α y' • y') - (c • y - c • y') := by rw [sub_smul, sub_smul]; abel
        _ = 0 := by rw [e3, sub_self]
    obtain ⟨h1, h2⟩ := coeffs_zero hy hy' e2
    linarith
  -- and therefore at any two non-zero vectors
  have hconst : ∀ y y' : E, y ≠ 0 → y' ≠ 0 → α y = α y' := by
    intro y y' hy hy'
    by_cases hmem : y' ∈ Submodule.span ℝ {y}
    · obtain ⟨z, hz⟩ := hdim y
      have hz' : z ∉ Submodule.span ℝ {y'} := by
        intro hzy'
        apply hz
        obtain ⟨a, ha⟩ := Submodule.mem_span_singleton.mp hzy'
        obtain ⟨b, hb⟩ := Submodule.mem_span_singleton.mp hmem
        rw [Submodule.mem_span_singleton]
        exact ⟨a * b, by rw [← ha, ← hb, smul_smul]⟩
      rw [hind y z hy hz, hind y' z hy' hz']
    · exact hind y y' hy hmem
  -- a non-zero vector exists
  obtain ⟨y₀, hy₀⟩ := hdim 0
  have hy₀0 : y₀ ≠ 0 := by
    intro h
    apply hy₀
    rw [h]
    exact Submodule.zero_mem _
  refine ⟨T 0, α y₀, hα0 y₀, fun y => ?_⟩
  by_cases hy : y = 0
  · rw [hy, smul_zero, add_zero]
  · rw [hconst y₀ y hy₀0 hy, ← hαy y]
    abel

/-- **Proposition 3.** In a space in which no single vector spans, a map
preserves the optimal assignments of samples of every size if and only if it
is `y ↦ t + λ y` with `λ ≥ 0`; samples of size two already decide. -/
theorem preservesOptimal_iff (hdim : ∀ y : E, ∃ z : E, z ∉ Submodule.span ℝ {y})
    (T : E → E) :
    PreservesOptimal T ↔ IsScalarAffine T :=
  ⟨fun h => scalarAffine_of_preservesOptimalAt_two hdim (h 2),
   preservesOptimal_of_scalarAffine⟩

theorem preservesOptimalAt_two_iff (hdim : ∀ y : E, ∃ z : E, z ∉ Submodule.span ℝ {y})
    (T : E → E) :
    PreservesOptimalAt T 2 ↔ IsScalarAffine T :=
  ⟨scalarAffine_of_preservesOptimalAt_two hdim,
   fun h => preservesOptimal_of_scalarAffine h 2⟩

/-- In a finite-dimensional space of dimension at least two no single vector
spans. -/
theorem exists_not_mem_span_singleton [FiniteDimensional ℝ E]
    (h : 2 ≤ Module.finrank ℝ E) (y : E) : ∃ z : E, z ∉ Submodule.span ℝ {y} := by
  by_contra hall
  push_neg at hall
  have htop : Submodule.span ℝ {y} = ⊤ := eq_top_iff.mpr (fun z _ => hall z)
  have h1 : Module.finrank ℝ (Submodule.span ℝ ({y} : Set E)) ≤ 1 := by
    have := finrank_span_le_card (R := ℝ) ({y} : Set E)
    simpa using this
  rw [htop, finrank_top] at h1
  omega

/-- **Proposition 3 in `ℝ^p`, `p ≥ 2`.** -/
theorem preservesOptimal_iff_euclidean {p : ℕ} (hp : 2 ≤ p)
    (T : EuclideanSpace ℝ (Fin p) → EuclideanSpace ℝ (Fin p)) :
    PreservesOptimal T ↔ IsScalarAffine T :=
  preservesOptimal_iff
    (exists_not_mem_span_singleton (by rw [finrank_euclideanSpace_fin]; exact hp)) T

/-! ## Dimension one -/

theorem norm_sub_sq_real' (a b : ℝ) : ‖a - b‖ ^ 2 = (a - b) ^ 2 := by
  rw [Real.norm_eq_abs, sq_abs]

/-- On the real line an optimal assignment pairs the reference points and the
generated points in the same order. -/
theorem monovary_of_isOptimal {n : ℕ} {x y : Fin n → ℝ} {σ : Equiv.Perm (Fin n)}
    (hσ : IsOptimal x y σ) : Monovary x (fun i => y (σ i)) := by
  intro i j hij
  by_contra hx
  push_neg at hx
  have hne : i ≠ j := by
    rintro rfl
    exact lt_irrefl _ hij
  have hcost : cost x y (σ * Equiv.swap i j) - cost x y σ
      = 2 * ((x i - x j) * (y (σ i) - y (σ j))) := by
    unfold cost
    rw [← Finset.sum_sub_distrib]
    rw [Fintype.sum_eq_add i j hne]
    · simp only [Equiv.Perm.coe_mul, Function.comp_apply, Equiv.swap_apply_left,
        Equiv.swap_apply_right, norm_sub_sq_real']
      ring
    · rintro k ⟨hki, hkj⟩
      simp only [Equiv.Perm.coe_mul, Function.comp_apply, Equiv.swap_apply_of_ne_of_ne hki hkj,
        sub_self]
  have h1 := hσ (σ * Equiv.swap i j)
  have h2 : 0 < (x i - x j) * (y (σ j) - y (σ i)) :=
    mul_pos (by linarith) (by linarith)
  linarith

/-- **Dimension one.** Every non-decreasing map of the real line preserves
every optimal assignment, for samples of every size. -/
theorem preservesOptimal_of_monotone {T : ℝ → ℝ} (hT : Monotone T) : PreservesOptimal T := by
  intro n x y σ hσ τ
  have hm := monovary_of_isOptimal hσ
  have hmT : Monovary x (fun i => T (y (σ i))) := by
    intro i j hij
    apply hm
    by_contra h
    push_neg at h
    exact absurd (hT h) (not_le.mpr hij)
  have hre := hmT.sum_mul_comp_perm_le_sum_mul (σ := σ⁻¹ * τ)
  simp only [Equiv.Perm.coe_mul, Function.comp_apply, Equiv.Perm.apply_inv_self] at hre
  unfold cost
  simp only [norm_sub_sq_real']
  have hsq : ∀ ρ : Equiv.Perm (Fin n), ∑ i, (x i - T (y (ρ i))) ^ 2
      = ∑ i, x i ^ 2 - 2 * ∑ i, x i * T (y (ρ i)) + ∑ j, T (y j) ^ 2 := by
    intro ρ
    have e : ∑ i, T (y (ρ i)) ^ 2 = ∑ j, T (y j) ^ 2 :=
      Equiv.sum_comp ρ (fun j => T (y j) ^ 2)
    rw [← e, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    ring
  rw [hsq σ, hsq τ]
  linarith

/-- `y ↦ y³` is non-decreasing. -/
theorem cube_monotone : Monotone (fun y : ℝ => y ^ 3) := by
  intro a b hab
  show a ^ 3 ≤ b ^ 3
  nlinarith [sq_nonneg (a + b), sq_nonneg a, sq_nonneg b, mul_nonneg (sub_nonneg.mpr hab)
    (add_nonneg (sq_nonneg (a + b)) (add_nonneg (sq_nonneg a) (sq_nonneg b)))]

/-- `y ↦ y³` is not of the form `t + λ y`. -/
theorem cube_not_scalarAffine : ¬ IsScalarAffine (fun y : ℝ => y ^ 3) := by
  rintro ⟨t, l, -, h⟩
  have h0 := h 0
  have h1 := h 1
  have h2 := h 2
  simp only [smul_eq_mul] at h0 h1 h2
  norm_num at h0 h1 h2
  linarith

/-- The costs after `y ↦ y³` are not an affine image of the costs before it:
for `x = y = (0, 1, 2)` two assignments cost the same before the map and
differently after it. -/
theorem cube_cost_not_affine :
    ¬ ∃ a b : ℝ, ∀ σ : Equiv.Perm (Fin 3),
      cost (![0, 1, 2] : Fin 3 → ℝ) (fun i => (![0, 1, 2] : Fin 3 → ℝ) i ^ 3) σ
        = a * cost (![0, 1, 2] : Fin 3 → ℝ) ![0, 1, 2] σ + b := by
  rintro ⟨a, b, h⟩
  have h1 := h (Equiv.swap 0 1)
  have h2 := h (Equiv.swap 1 2)
  simp only [cost, Fin.sum_univ_three, norm_sub_sq_real'] at h1 h2
  simp [Equiv.swap_apply_of_ne_of_ne] at h1 h2
  norm_num at h1 h2
  linarith

end Assignment

end CertgenBridge
