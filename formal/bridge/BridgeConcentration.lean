import BridgeBracket
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Exp

/-!
# Laws on a bounded set: concentration of the plug-in distance
(Proposition 9 (iii), Lemma 1 (iv))

When every point of the samples lies in a set `K` of diameter at most `R`,
moving one point changes the optimal assignment cost by at most `R²`
(`abs_mincost_update_le`): the optimal assignment of the old samples is an
assignment of the new ones, and it changes one term of the sum. So the
squared plug-in distance has **bounded differences** `R² / n` in each of the
`2n` points (`D2pair_boundedDiff`), and the corrected difference
`Δ̃ = D²(X, Y_A) - D²(X, Y_B) - g` with a fixed correction `g` has bounded
differences `2R² / n` in each reference point and `R² / n` in each generated
point (`Dtilde_boundedDiff`). Nothing here uses densities, moments of higher
order or the dimension; atoms are allowed.

Two classical inequalities for functions of independent coordinates with
bounded differences `cᵢ` enter as cited hypotheses, in the way the theorem
of del Barrio and Loubes enters `BridgeBracket.lean`: the interface of the
core has no notion of independence, so each is stated as the property of the
sample `Z` that the cited theorem provides when the coordinates of `Z` are
independent and take values in `K`.

* `McDiarmidLower`: `P(f(Z) - E f(Z) ≤ -t) ≤ exp(-2t² / Σᵢ cᵢ²)` for `t > 0`
  (McDiarmid 1989; Boucheron, Lugosi and Massart 2013, Theorem 6.2).
* `EfronSteinBD`: `Var f(Z) ≤ Σᵢ cᵢ² / 4` (the Efron–Stein inequality with
  bounded differences; Boucheron, Lugosi and Massart 2013, Corollary 3.2).

From them:

* **Proposition 9 (iii)** (`bounded_equivalence_level`,
  `bounded_upper_bound_coverage`, and `bounded_equivalence_level_w2`,
  `bounded_upper_bound_coverage_w2` with `W₂(P, Q)` itself): with the
  margin `t = R² (log(1/α) / n)^{1/2}`, the test that declares
  `W₂(P, Q) < δ₀` when `D² ≤ δ₀² - t` has level at most `α`, and
  `(D² + t)^{1/2}` covers `W₂(P, Q)` with probability at least `1 - α`, for
  every `n`. The upper bound `W₂² ≤ E D²` of Proposition 5 is the only other
  input.
* **Lemma 1 (iv)** (`var_D2pair_le`, `var_Dtilde_le`):
  `Var D² ≤ R⁴ / (2n)` and `Var Δ̃ ≤ 3R⁴ / (2n)` for every `n`.

The statements of the paper proved here are indexed, and their axioms
pinned, in `BridgePaper.lean`.
-/

open Finset

namespace CertgenBridge
namespace Concentration

open Certgen CertgenBridge.Expect CertgenBridge.Assignment CertgenBridge.Bracket

variable {S : Type*} [NormedAddCommGroup S]

/-! ## Bounded differences of the assignment cost -/

/-- Replacing the point `x k` by `u` changes the cost of an assignment `σ` in
one term. -/
theorem cost_update {n : ℕ} (x y : Fin n → S) (k : Fin n) (u : S)
    (σ : Equiv.Perm (Fin n)) :
    Assignment.cost (Function.update x k u) y σ
      = Assignment.cost x y σ + (‖u - y (σ k)‖ ^ 2 - ‖x k - y (σ k)‖ ^ 2) := by
  unfold Assignment.cost
  have h : ∀ i, ‖Function.update x k u i - y (σ i)‖ ^ 2
      = ‖x i - y (σ i)‖ ^ 2
        + (if i = k then ‖u - y (σ k)‖ ^ 2 - ‖x k - y (σ k)‖ ^ 2 else 0) := by
    intro i
    by_cases hi : i = k
    · subst hi
      simp
    · simp [Function.update_of_ne hi, hi]
  rw [Finset.sum_congr rfl (fun i _ => h i), Finset.sum_add_distrib, Finset.sum_ite_eq']
  simp

/-- If the new point is within squared distance `r` of every point of `y`,
the optimal cost grows by at most `r`: the optimal assignment of the old
samples is an assignment of the new ones. -/
theorem mincost_update_le {n : ℕ} (x y : Fin n → S) (k : Fin n) (u : S) {r : ℝ}
    (hu : ∀ j, ‖u - y j‖ ^ 2 ≤ r) :
    mincost (Function.update x k u) y ≤ mincost x y + r := by
  obtain ⟨σ, hσ⟩ := exists_isOptimal x y
  calc mincost (Function.update x k u) y ≤ Assignment.cost (Function.update x k u) y σ :=
        mincost_le _ _ σ
    _ = Assignment.cost x y σ + (‖u - y (σ k)‖ ^ 2 - ‖x k - y (σ k)‖ ^ 2) :=
        cost_update x y k u σ
    _ ≤ mincost x y + r := by
        rw [mincost_eq_of_isOptimal hσ]
        have h1 := hu (σ k)
        have h2 := sq_nonneg ‖x k - y (σ k)‖
        linarith

/-- **Bounded differences of the optimal cost.** If the old and the new
point are each within squared distance `r` of every point of `y`, the
optimal assignment cost changes by at most `r`. -/
theorem abs_mincost_update_le {n : ℕ} (x y : Fin n → S) (k : Fin n) (u : S) {r : ℝ}
    (hu : ∀ j, ‖u - y j‖ ^ 2 ≤ r) (hx : ∀ j, ‖x k - y j‖ ^ 2 ≤ r) :
    |mincost (Function.update x k u) y - mincost x y| ≤ r := by
  rw [abs_le]
  constructor
  · have h := mincost_update_le (Function.update x k u) y k (x k) hx
    rw [Function.update_idem, Function.update_eq_self] at h
    linarith
  · have := mincost_update_le x y k u hu
    linarith

/-- `K` has diameter at most `R`. -/
def DiamLE (K : Set S) (R : ℝ) : Prop := ∀ a ∈ K, ∀ b ∈ K, ‖a - b‖ ≤ R

theorem sq_norm_sub_le {K : Set S} {R : ℝ} (hK : DiamLE K R) {a b : S} (ha : a ∈ K)
    (hb : b ∈ K) : ‖a - b‖ ^ 2 ≤ R ^ 2 :=
  pow_le_pow_left₀ (norm_nonneg _) (hK a ha b hb) 2

/-- **Bounded differences of the plug-in distance**, first sample: for
samples in a set of diameter `R`, replacing one point of `x` by a point of
the set changes `D²(x, y)` by at most `R² / n`. -/
theorem abs_D2_update_le {n : ℕ} (hn : 0 < n) {K : Set S} {R : ℝ} (hK : DiamLE K R)
    (x y : Fin n → S) (hx : ∀ i, x i ∈ K) (hy : ∀ j, y j ∈ K) (k : Fin n) {u : S}
    (hu : u ∈ K) : |D2 (Function.update x k u) y - D2 x y| ≤ R ^ 2 / n := by
  have hpos : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  unfold D2
  rw [← sub_div, abs_div, abs_of_pos hpos]
  exact div_le_div_of_nonneg_right
    (abs_mincost_update_le x y k u (fun j => sq_norm_sub_le hK hu (hy j))
      (fun j => sq_norm_sub_le hK (hx k) (hy j))) hpos.le

/-- **Bounded differences of the plug-in distance**, second sample. -/
theorem abs_D2_update_right_le {n : ℕ} (hn : 0 < n) {K : Set S} {R : ℝ} (hK : DiamLE K R)
    (x y : Fin n → S) (hx : ∀ i, x i ∈ K) (hy : ∀ j, y j ∈ K) (k : Fin n) {u : S}
    (hu : u ∈ K) : |D2 x (Function.update y k u) - D2 x y| ≤ R ^ 2 / n := by
  rw [D2_comm x, D2_comm x]
  exact abs_D2_update_le hn hK y x hy hx k hu

/-! ## Functions of the joint sample -/

section Joint

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- `f` has **bounded differences** `c` on samples with values in `K`:
replacing the coordinate `i` by a point of `K` changes `f` by at most `cᵢ`. -/
def BoundedDiff (K : Set S) (f : (ι → S) → ℝ) (c : ι → ℝ) : Prop :=
  ∀ z : ι → S, (∀ i, z i ∈ K) → ∀ i, ∀ u ∈ K, |f (Function.update z i u) - f z| ≤ c i

end Joint

/-- The squared plug-in distance as a function of the joint sample `(X, Y)`,
indexed by `Fin n ⊕ Fin n`. -/
noncomputable def D2pair {n : ℕ} (z : Fin n ⊕ Fin n → S) : ℝ :=
  D2 (z ∘ Sum.inl) (z ∘ Sum.inr)

/-- `D²` has bounded differences `R² / n` in each of its `2n` points. -/
theorem D2pair_boundedDiff {n : ℕ} (hn : 0 < n) {K : Set S} {R : ℝ} (hK : DiamLE K R) :
    BoundedDiff K (D2pair (n := n)) (fun _ => R ^ 2 / n) := by
  intro z hz i u hu
  rcases i with k | k
  · have e1 : Function.update z (Sum.inl k) u ∘ Sum.inl = Function.update (z ∘ Sum.inl) k u :=
      Function.update_comp_eq_of_injective z Sum.inl_injective k u
    have e2 : Function.update z (Sum.inl k) u ∘ Sum.inr = z ∘ Sum.inr :=
      Function.update_comp_eq_of_forall_ne z u (fun _ => Sum.inr_ne_inl)
    unfold D2pair
    rw [e1, e2]
    exact abs_D2_update_le hn hK _ _ (fun _ => hz _) (fun _ => hz _) k hu
  · have e1 : Function.update z (Sum.inr k) u ∘ Sum.inr = Function.update (z ∘ Sum.inr) k u :=
      Function.update_comp_eq_of_injective z Sum.inr_injective k u
    have e2 : Function.update z (Sum.inr k) u ∘ Sum.inl = z ∘ Sum.inl :=
      Function.update_comp_eq_of_forall_ne z u (fun _ => Sum.inl_ne_inr)
    unfold D2pair
    rw [e1, e2]
    exact abs_D2_update_right_le hn hK _ _ (fun _ => hz _) (fun _ => hz _) k hu

theorem sum_sq_D2pair {n : ℕ} (hn : 0 < n) (R : ℝ) :
    ∑ _i : Fin n ⊕ Fin n, (R ^ 2 / n) ^ 2 = 2 * R ^ 4 / n := by
  have hpos : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_sum, Fintype.card_fin, nsmul_eq_mul]
  push_cast
  field_simp
  ring

/-- The corrected difference `Δ̃ = D²(X, Y_A) - D²(X, Y_B) - g` with a fixed
correction `g`, as a function of the joint sample `(X, Y_A, Y_B)`, indexed by
`Fin n ⊕ (Fin n ⊕ Fin n)`. -/
noncomputable def Dtilde {n : ℕ} (g : ℝ) (z : Fin n ⊕ (Fin n ⊕ Fin n) → S) : ℝ :=
  D2 (z ∘ Sum.inl) (z ∘ (Sum.inr ∘ Sum.inl)) - D2 (z ∘ Sum.inl) (z ∘ (Sum.inr ∘ Sum.inr)) - g

/-- The bounded differences of `Δ̃`: `2R² / n` in each reference point and
`R² / n` in each generated point. -/
noncomputable def DtildeConst (n : ℕ) (R : ℝ) : Fin n ⊕ (Fin n ⊕ Fin n) → ℝ :=
  Sum.elim (fun _ => 2 * (R ^ 2 / n)) (fun _ => R ^ 2 / n)

theorem Dtilde_boundedDiff {n : ℕ} (hn : 0 < n) {K : Set S} {R : ℝ} (hK : DiamLE K R)
    (g : ℝ) : BoundedDiff K (Dtilde (n := n) g) (DtildeConst n R) := by
  intro z hz i u hu
  have hA : Function.Injective (Sum.inr ∘ Sum.inl : Fin n → Fin n ⊕ (Fin n ⊕ Fin n)) :=
    Sum.inr_injective.comp Sum.inl_injective
  have hB : Function.Injective (Sum.inr ∘ Sum.inr : Fin n → Fin n ⊕ (Fin n ⊕ Fin n)) :=
    Sum.inr_injective.comp Sum.inr_injective
  rcases i with k | k | k
  · have e0 : Function.update z (Sum.inl k) u ∘ Sum.inl = Function.update (z ∘ Sum.inl) k u :=
      Function.update_comp_eq_of_injective z Sum.inl_injective k u
    have e1 : Function.update z (Sum.inl k) u ∘ (Sum.inr ∘ Sum.inl) = z ∘ (Sum.inr ∘ Sum.inl) :=
      Function.update_comp_eq_of_forall_ne z u (fun _ => Sum.inr_ne_inl)
    have e2 : Function.update z (Sum.inl k) u ∘ (Sum.inr ∘ Sum.inr) = z ∘ (Sum.inr ∘ Sum.inr) :=
      Function.update_comp_eq_of_forall_ne z u (fun _ => Sum.inr_ne_inl)
    unfold Dtilde
    rw [e0, e1, e2]
    have h1 := abs_D2_update_le hn hK (z ∘ Sum.inl) (z ∘ (Sum.inr ∘ Sum.inl))
      (fun _ => hz _) (fun _ => hz _) k hu
    have h2 := abs_D2_update_le hn hK (z ∘ Sum.inl) (z ∘ (Sum.inr ∘ Sum.inr))
      (fun _ => hz _) (fun _ => hz _) k hu
    show _ ≤ 2 * (R ^ 2 / n)
    rw [abs_le] at h1 h2 ⊢
    constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]
  · have e0 : Function.update z (Sum.inr (Sum.inl k)) u ∘ Sum.inl = z ∘ Sum.inl :=
      Function.update_comp_eq_of_forall_ne z u (fun _ => Sum.inl_ne_inr)
    have e1 : Function.update z (Sum.inr (Sum.inl k)) u ∘ (Sum.inr ∘ Sum.inl)
        = Function.update (z ∘ (Sum.inr ∘ Sum.inl)) k u :=
      Function.update_comp_eq_of_injective z hA k u
    have e2 : Function.update z (Sum.inr (Sum.inl k)) u ∘ (Sum.inr ∘ Sum.inr)
        = z ∘ (Sum.inr ∘ Sum.inr) :=
      Function.update_comp_eq_of_forall_ne z u
        (fun _ h => Sum.inr_ne_inl (Sum.inr_injective h))
    unfold Dtilde
    rw [e0, e1, e2]
    have h1 := abs_D2_update_right_le hn hK (z ∘ Sum.inl) (z ∘ (Sum.inr ∘ Sum.inl))
      (fun _ => hz _) (fun _ => hz _) k hu
    show _ ≤ R ^ 2 / n
    rw [abs_le] at h1 ⊢
    constructor <;> linarith [h1.1, h1.2]
  · have e0 : Function.update z (Sum.inr (Sum.inr k)) u ∘ Sum.inl = z ∘ Sum.inl :=
      Function.update_comp_eq_of_forall_ne z u (fun _ => Sum.inl_ne_inr)
    have e1 : Function.update z (Sum.inr (Sum.inr k)) u ∘ (Sum.inr ∘ Sum.inl)
        = z ∘ (Sum.inr ∘ Sum.inl) :=
      Function.update_comp_eq_of_forall_ne z u
        (fun _ h => Sum.inl_ne_inr (Sum.inr_injective h))
    have e2 : Function.update z (Sum.inr (Sum.inr k)) u ∘ (Sum.inr ∘ Sum.inr)
        = Function.update (z ∘ (Sum.inr ∘ Sum.inr)) k u :=
      Function.update_comp_eq_of_injective z hB k u
    unfold Dtilde
    rw [e0, e1, e2]
    have h2 := abs_D2_update_right_le hn hK (z ∘ Sum.inl) (z ∘ (Sum.inr ∘ Sum.inr))
      (fun _ => hz _) (fun _ => hz _) k hu
    show _ ≤ R ^ 2 / n
    rw [abs_le] at h2 ⊢
    constructor <;> linarith [h2.1, h2.2]

theorem sum_sq_DtildeConst {n : ℕ} (hn : 0 < n) (R : ℝ) :
    ∑ i, DtildeConst n R i ^ 2 = 6 * R ^ 4 / n := by
  have hpos : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  simp only [DtildeConst, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp
  ring

/-! ## The cited inequalities -/

section Cited

variable {Ω : Type*} [Expectation ℝ Ω] {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- **McDiarmid's inequality, lower tail** (McDiarmid 1989; Boucheron,
Lugosi and Massart 2013, Theorem 6.2), as a property of the sample `Z`: for
every function with bounded differences `c` on samples in `K` and every
`t > 0`, `P(f(Z) - E f(Z) ≤ -t) ≤ exp(-2t² / Σᵢ cᵢ²)`. The cited theorem
gives it when the coordinates of `Z` are independent with values in `K`. -/
def McDiarmidLower (K : Set S) (Z : Ω → ι → S) : Prop :=
  ∀ (f : (ι → S) → ℝ) (c : ι → ℝ), BoundedDiff K f c → ∀ t : ℝ, 0 < t →
    prb (fun ω => f (Z ω) - Expect.E (fun ω' => f (Z ω')) ≤ -t)
      ≤ Real.exp (-(2 * t ^ 2) / ∑ i, c i ^ 2)

/-- **The Efron–Stein inequality with bounded differences** (Boucheron,
Lugosi and Massart 2013, Corollary 3.2), as a property of the sample `Z`:
for every function with bounded differences `c` on samples in `K`,
`Var f(Z) ≤ Σᵢ cᵢ² / 4`. The cited theorem gives it when the coordinates of
`Z` are independent with values in `K`. -/
def EfronSteinBD (K : Set S) (Z : Ω → ι → S) : Prop :=
  ∀ (f : (ι → S) → ℝ) (c : ι → ℝ), BoundedDiff K f c →
    var (fun ω => f (Z ω)) ≤ (∑ i, c i ^ 2) / 4

end Cited

/-! ## Proposition 9 (iii): a bound for every `n` -/

/-- The margin `R² (log(1/α) / n)^{1/2}` of Proposition 9 (iii). -/
noncomputable def boundedMargin (n : ℕ) (R α : ℝ) : ℝ := R ^ 2 * √(Real.log (1 / α) / n)

theorem boundedMargin_pos {n : ℕ} (hn : 0 < n) {R α : ℝ} (hR : 0 < R) (hα0 : 0 < α)
    (hα1 : α < 1) : 0 < boundedMargin n R α := by
  have hl : 0 < Real.log (1 / α) := Real.log_pos (by rw [lt_div_iff₀ hα0]; linarith)
  have hpos : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  exact mul_pos (by positivity) (Real.sqrt_pos.mpr (div_pos hl hpos))

/-- McDiarmid's bound at the margin is `α`. -/
theorem exp_boundedMargin {n : ℕ} (hn : 0 < n) {R α : ℝ} (hR : 0 < R) (hα0 : 0 < α)
    (hα1 : α < 1) :
    Real.exp (-(2 * boundedMargin n R α ^ 2) / ∑ _i : Fin n ⊕ Fin n, (R ^ 2 / n) ^ 2) = α := by
  have hl : 0 ≤ Real.log (1 / α) :=
    Real.log_nonneg (by rw [le_div_iff₀ hα0]; linarith)
  have hpos : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hR4 : 0 < R ^ 4 := by positivity
  rw [sum_sq_D2pair hn, boundedMargin, mul_pow, Real.sq_sqrt (div_nonneg hl hpos.le)]
  have e : -(2 * ((R ^ 2) ^ 2 * (Real.log (1 / α) / n))) / (2 * R ^ 4 / n)
      = -Real.log (1 / α) := by
    field_simp
    ring
  rw [e, Real.exp_neg, Real.exp_log (by positivity), one_div, inv_inv]

section Prob

variable {Ω : Type*} [Expectation ℝ Ω]

/-- **Proposition 9 (iii), the level.** For samples in a set of diameter `R`
satisfying McDiarmid's inequality, under `W₂(P, Q) ≥ δ₀` (with `W₂² ≤ E D²`,
the upper bound of Proposition 5) the test that declares `W₂(P, Q) < δ₀`
when `D² ≤ δ₀² - R² (log(1/α)/n)^{1/2}` does so with probability at most
`α`, for every `n`. -/
theorem bounded_equivalence_level {n : ℕ} (hn : 0 < n) {K : Set S} {R α δ₀ W : ℝ}
    (hR : 0 < R) (hK : DiamLE K R) (hα0 : 0 < α) (hα1 : α < 1)
    (Z : Ω → Fin n ⊕ Fin n → S) (hM : McDiarmidLower K Z)
    (hδ : 0 ≤ δ₀) (hH0 : δ₀ ≤ W) (hup : W ^ 2 ≤ Expect.E (fun ω => D2pair (Z ω))) :
    prb (fun ω => D2pair (Z ω) ≤ δ₀ ^ 2 - boundedMargin n R α) ≤ α := by
  have ht := boundedMargin_pos hn hR hα0 hα1
  calc prb (fun ω => D2pair (Z ω) ≤ δ₀ ^ 2 - boundedMargin n R α)
      ≤ prb (fun ω => D2pair (Z ω) - Expect.E (fun ω' => D2pair (Z ω'))
          ≤ -boundedMargin n R α) :=
        (equivalence_level_step hδ hH0 (fun ω => D2pair (Z ω))
          (fun _ => boundedMargin n R α) hup).1
    _ ≤ Real.exp (-(2 * boundedMargin n R α ^ 2) / ∑ _i : Fin n ⊕ Fin n, (R ^ 2 / n) ^ 2) :=
        hM _ _ (D2pair_boundedDiff hn hK) _ ht
    _ = α := exp_boundedMargin hn hR hα0 hα1

/-- **Proposition 9 (iii), the coverage.** Under the hypotheses of
`bounded_equivalence_level`, `(D² + R² (log(1/α)/n)^{1/2})^{1/2}` falls
below `W` with probability at most `α`, for every `n`. -/
theorem bounded_upper_bound_coverage {n : ℕ} (hn : 0 < n) {K : Set S} {R α W : ℝ}
    (hR : 0 < R) (hK : DiamLE K R) (hα0 : 0 < α) (hα1 : α < 1)
    (Z : Ω → Fin n ⊕ Fin n → S) (hM : McDiarmidLower K Z)
    (hup : W ^ 2 ≤ Expect.E (fun ω => D2pair (Z ω))) :
    prb (fun ω => √(D2pair (Z ω) + boundedMargin n R α) < W) ≤ α := by
  have ht := boundedMargin_pos hn hR hα0 hα1
  calc prb (fun ω => √(D2pair (Z ω) + boundedMargin n R α) < W)
      ≤ prb (fun ω => D2pair (Z ω) - Expect.E (fun ω' => D2pair (Z ω'))
          ≤ -boundedMargin n R α) := by
        apply prb_mono
        intro ω hω
        have hW : 0 < W := lt_of_le_of_lt (Real.sqrt_nonneg _) hω
        have hmiss := (Real.sqrt_lt' hW).mp hω
        linarith
    _ ≤ Real.exp (-(2 * boundedMargin n R α ^ 2) / ∑ _i : Fin n ⊕ Fin n, (R ^ 2 / n) ^ 2) :=
        hM _ _ (D2pair_boundedDiff hn hK) _ ht
    _ = α := exp_boundedMargin hn hR hα0 hα1

/-- `(W₂²)^{1/2}` squared is at most `E D²`, from Proposition 5. -/
theorem sq_sqrt_w2sq_le {n : ℕ} (hn : 0 < n) (Z : Ω → Fin n ⊕ Fin n → S) {P Q : Law S}
    (hX : ExpectedEmpirical hn (fun ω => Z ω ∘ Sum.inl) P)
    (hY : ExpectedEmpirical hn (fun ω => Z ω ∘ Sum.inr) Q) :
    √(w2sq P Q) ^ 2 ≤ Expect.E (fun ω => D2pair (Z ω)) := by
  by_cases h : 0 ≤ w2sq P Q
  · rw [Real.sq_sqrt h]
    exact w2sq_le_E_D2 hn hX hY
  · rw [Real.sqrt_eq_zero'.mpr (le_of_not_le h)]
    simpa using E_nonneg (Ω := Ω) (fun ω => D2_nonneg ((Z ω) ∘ Sum.inl) ((Z ω) ∘ Sum.inr))

/-- **Proposition 9 (iii), the level**, for `W₂(P, Q)` itself: if the
points of `X` have law `P` and those of `Y` law `Q`, and
`W₂(P, Q) ≥ δ₀`, the test declares `W₂(P, Q) < δ₀` with probability at
most `α`, for every `n`. -/
theorem bounded_equivalence_level_w2 {n : ℕ} (hn : 0 < n) {K : Set S} {R α δ₀ : ℝ}
    (hR : 0 < R) (hK : DiamLE K R) (hα0 : 0 < α) (hα1 : α < 1)
    (Z : Ω → Fin n ⊕ Fin n → S) (hM : McDiarmidLower K Z) {P Q : Law S}
    (hX : ExpectedEmpirical hn (fun ω => Z ω ∘ Sum.inl) P)
    (hY : ExpectedEmpirical hn (fun ω => Z ω ∘ Sum.inr) Q)
    (hδ : 0 ≤ δ₀) (hH0 : δ₀ ≤ √(w2sq P Q)) :
    prb (fun ω => D2pair (Z ω) ≤ δ₀ ^ 2 - boundedMargin n R α) ≤ α :=
  bounded_equivalence_level hn hR hK hα0 hα1 Z hM hδ hH0 (sq_sqrt_w2sq_le hn Z hX hY)

/-- **Proposition 9 (iii), the coverage**, for `W₂(P, Q)` itself. -/
theorem bounded_upper_bound_coverage_w2 {n : ℕ} (hn : 0 < n) {K : Set S} {R α : ℝ}
    (hR : 0 < R) (hK : DiamLE K R) (hα0 : 0 < α) (hα1 : α < 1)
    (Z : Ω → Fin n ⊕ Fin n → S) (hM : McDiarmidLower K Z) {P Q : Law S}
    (hX : ExpectedEmpirical hn (fun ω => Z ω ∘ Sum.inl) P)
    (hY : ExpectedEmpirical hn (fun ω => Z ω ∘ Sum.inr) Q) :
    prb (fun ω => √(D2pair (Z ω) + boundedMargin n R α) < √(w2sq P Q)) ≤ α :=
  bounded_upper_bound_coverage hn hR hK hα0 hα1 Z hM (sq_sqrt_w2sq_le hn Z hX hY)

/-! ## Lemma 1 (iv): the variance for every `n` -/

/-- **Lemma 1 (iv)**, one distance: `Var D² ≤ R⁴ / (2n)` for samples in a
set of diameter `R` satisfying the Efron–Stein inequality. -/
theorem var_D2pair_le {n : ℕ} (hn : 0 < n) {K : Set S} {R : ℝ} (hK : DiamLE K R)
    (Z : Ω → Fin n ⊕ Fin n → S) (hES : EfronSteinBD K Z) :
    var (fun ω => D2pair (Z ω)) ≤ R ^ 4 / (2 * n) := by
  have h := hES _ _ (D2pair_boundedDiff hn hK)
  rw [sum_sq_D2pair hn] at h
  have hpos : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  calc var (fun ω => D2pair (Z ω)) ≤ 2 * R ^ 4 / n / 4 := h
    _ = R ^ 4 / (2 * n) := by field_simp; ring

/-- **Lemma 1 (iv)**: for laws in a set of diameter `R`, with the correction
fixed, `Var Δ̃ ≤ 3R⁴ / (2n)` for every `n`, so `n Var Δ̃` stays bounded. -/
theorem var_Dtilde_le {n : ℕ} (hn : 0 < n) {K : Set S} {R : ℝ} (hK : DiamLE K R) (g : ℝ)
    (Z : Ω → Fin n ⊕ (Fin n ⊕ Fin n) → S) (hES : EfronSteinBD K Z) :
    var (fun ω => Dtilde g (Z ω)) ≤ 3 * R ^ 4 / (2 * n) := by
  have h := hES _ _ (Dtilde_boundedDiff hn hK g)
  rw [sum_sq_DtildeConst hn] at h
  have hpos : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  calc var (fun ω => Dtilde g (Z ω)) ≤ 6 * R ^ 4 / n / 4 := h
    _ = 3 * R ^ 4 / (2 * n) := by field_simp; ring

end Prob

end Concentration
end CertgenBridge
