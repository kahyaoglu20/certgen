import BridgeExpectation
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Topology.MetricSpace.Pseudo.Lemmas
import Mathlib.Topology.Instances.Real

/-!
# Designing a comparison (Propositions 8, 10 and 11, Lemma 1)

* **Proposition 8, level** (`mds_level`): the test that rejects when
  `D² > φ₂(n) + k_α σ₀`, with `k_α² = (1 - α)/α`, has level `α`, by
  Cantelli's inequality. Its constants make it distribution-free.
* **Proposition 8, power** (`mds_power`): against a translation with
  `E D²_v = φ₂(n) + ‖v‖²` and `Var D²_v ≤ σ₀² + 8 ‖v‖² ‖Σ‖ / n`
  (Proposition 4 with `v'Σv ≤ ‖Σ‖ ‖v‖²`), the power is at least `1 - β`
  once `‖v‖² ≥ MDS(n)²`.
* **Proposition 10** (`linear_part_variance`, `slutsky`, `nstar_spec`):
  the variance of the linear part of the difference of two corrected
  distances is `σ²_AB` for every `n`; a linear part with a continuous limit
  law plus a remainder that vanishes in probability has the same limit law
  (Slutsky's step, applied to the expansion of Assumption A2); and the size
  at which the minimum detectable difference reaches `Δ`. The central limit
  theorem for the linear part, a sum of independent terms, is cited and
  enters `slutsky` as a hypothesis.
* **Lemma 1** (`joint_remainder`, `geo_error`, `geo_error_sq`,
  `geo_error_mean_sq`): the joint remainder from the two marginal ones, and
  the error of the estimated geometric correction. The order of the floors
  (Fournier and Guillin, 2015, and a covering bound) and the theorem of del
  Barrio and Loubes (2019) are cited.
* **Proposition 11** (`inversion_deriv_logC`, `inversion_deriv_exponent`,
  `inversion_log_ratio`): for `n† = (C / f)^{d_eff}`,
  `∂ log n† / ∂ log C = d_eff` and
  `∂ log n† / ∂ d_eff = log (C / f) = log n† / d_eff`, as derivatives of
  real functions. The core proves the same content as exact identities in
  log coordinates (`Sizing.sensitivity_asymmetry`).
-/

namespace CertgenBridge
namespace Design

open Certgen CertgenBridge.Expect

variable {Ω : Type*} [Expectation ℝ Ω]

/-! ## Proposition 8 -/

theorem var_neg (W : Ω → ℝ) : var (fun ω => -W ω) = var W := by
  unfold var
  rw [E_neg]
  apply E_congr
  intro ω
  ring

/-- **Proposition 8, the level.** With `k_α ≥ 0`, `k_α² = (1 - α)/α` and
`σ₀² = Var D²_0 > 0`, the test that rejects when `D²_0 > E D²_0 + k_α σ₀`
rejects with probability at most `α`. -/
theorem mds_level {α kα : ℝ} (hα0 : 0 < α) (hα1 : α < 1) (hk0 : 0 ≤ kα)
    (hk : kα ^ 2 = (1 - α) / α) (D : Ω → ℝ) (hσ : 0 < var D) :
    prb (fun ω => Expect.E D + kα * √(var D) < D ω) ≤ α := by
  have hα : α ≠ 0 := hα0.ne'
  have hv : var D ≠ 0 := hσ.ne'
  have hk2 : 0 < kα ^ 2 := by rw [hk]; exact div_pos (by linarith) hα0
  have hkpos : 0 < kα := by
    rcases eq_or_lt_of_le hk0 with h | h
    · rw [← h] at hk2; norm_num at hk2
    · exact h
  have hσ0 : 0 < √(var D) := Real.sqrt_pos.mpr hσ
  have hs : 0 < kα * √(var D) := mul_pos hkpos hσ0
  have h3 : var D / (var D + (kα * √(var D)) ^ 2) = α := by
    have h1 : 0 < (1 - α) / α := div_pos (by linarith) hα0
    have hden : var D + (1 - α) / α * var D ≠ 0 := ne_of_gt (by nlinarith [mul_pos h1 hσ])
    rw [mul_pow, Real.sq_sqrt hσ.le, hk, div_eq_iff hden]
    field_simp
    ring
  calc prb (fun ω => Expect.E D + kα * √(var D) < D ω)
      ≤ prb (fun ω => kα * √(var D) ≤ D ω - Expect.E D) :=
        prb_mono (fun ω h => by linarith)
    _ ≤ var D / (var D + (kα * √(var D)) ^ 2) := cantelli D hs
    _ = α := h3

/-- **Proposition 8, the power.** Let `b = k_α σ₀ + 4 k_β² S / n` and
`MDS² = b + (b² - (k_α² - k_β²) σ₀²)^{1/2}`. If `E D²_v = φ + u`,
`Var D²_v ≤ σ₀² + 8 u S / n` and `u ≥ MDS²`, the test of `mds_level` accepts
with probability at most `β`, so its power is at least `1 - β`. -/
theorem mds_power {β kα kβ φ σ₀ u S n : ℝ} (hβ0 : 0 < β) (hβ1 : β < 1)
    (hkα : 0 ≤ kα) (hkβ : kβ ^ 2 = (1 - β) / β)
    (hσ₀ : 0 < σ₀) (hS : 0 ≤ S) (hn : 0 < n) (Dv : Ω → ℝ)
    (hmean : Expect.E Dv = φ + u) (hvar : var Dv ≤ σ₀ ^ 2 + 8 * u * S / n)
    (hu : kα * σ₀ + 4 * kβ ^ 2 * S / n
      + √((kα * σ₀ + 4 * kβ ^ 2 * S / n) ^ 2 - (kα ^ 2 - kβ ^ 2) * σ₀ ^ 2) ≤ u) :
    prb (fun ω => Dv ω ≤ φ + kα * σ₀) ≤ β := by
  obtain ⟨b, hb⟩ : ∃ b, b = kα * σ₀ + 4 * kβ ^ 2 * S / n := ⟨_, rfl⟩
  rw [← hb] at hu
  obtain ⟨disc, hdisc⟩ : ∃ d, d = b ^ 2 - (kα ^ 2 - kβ ^ 2) * σ₀ ^ 2 := ⟨_, rfl⟩
  rw [← hdisc] at hu
  have hkβpos : 0 < kβ ^ 2 := by rw [hkβ]; exact div_pos (by linarith) hβ0
  have hq : 0 ≤ 4 * kβ ^ 2 * S / n := by positivity
  have hkσ : 0 ≤ kα * σ₀ := mul_nonneg hkα hσ₀.le
  have hbk : kα * σ₀ ≤ b := by rw [hb]; linarith
  have hdisc0 : 0 ≤ disc := by
    have h1 : (kα * σ₀) ^ 2 ≤ b ^ 2 := pow_le_pow_left₀ hkσ hbk 2
    have h2 := sq_nonneg (kβ * σ₀)
    have e : b ^ 2 - (kα ^ 2 - kβ ^ 2) * σ₀ ^ 2 = (b ^ 2 - (kα * σ₀) ^ 2) + (kβ * σ₀) ^ 2 := by
      ring
    rw [hdisc, e]
    linarith
  have hr0 : 0 ≤ √disc := Real.sqrt_nonneg _
  have hsq : disc ≤ (u - b) ^ 2 := by
    have := pow_le_pow_left₀ hr0 (show √disc ≤ u - b by linarith) 2
    rwa [Real.sq_sqrt hdisc0] at this
  have hu0 : 0 ≤ u := by linarith
  -- s = u - k_α σ₀ and the key inequality s² ≥ k_β² σ_v²
  have hs0 : 0 ≤ u - kα * σ₀ := by linarith
  have hkey : kβ ^ 2 * (σ₀ ^ 2 + 8 * u * S / n) ≤ (u - kα * σ₀) ^ 2 := by
    have e : (u - kα * σ₀) ^ 2 - kβ ^ 2 * (σ₀ ^ 2 + 8 * u * S / n) = (u - b) ^ 2 - disc := by
      rw [hdisc, hb]
      field_simp
      ring
    linarith
  have hσv : 0 < σ₀ ^ 2 + 8 * u * S / n := by
    have : 0 ≤ 8 * u * S / n := by positivity
    have : 0 < σ₀ ^ 2 := by positivity
    linarith
  have hspos : 0 < u - kα * σ₀ := by
    have h2 : 0 < (u - kα * σ₀) ^ 2 := lt_of_lt_of_le (mul_pos hkβpos hσv) hkey
    rcases eq_or_lt_of_le hs0 with h | h
    · rw [← h] at h2; norm_num at h2
    · exact h
  -- Cantelli's inequality for W = -D²_v
  obtain ⟨W, hW⟩ : ∃ W : Ω → ℝ, W = fun ω => -Dv ω := ⟨_, rfl⟩
  have hEW : Expect.E W = -(φ + u) := by rw [hW, E_neg, hmean]
  have hvW : var W = var Dv := by rw [hW, var_neg]
  have hc := cantelli W hspos
  rw [hvW] at hc
  have hev : prb (fun ω => Dv ω ≤ φ + kα * σ₀)
      ≤ prb (fun ω => u - kα * σ₀ ≤ W ω - Expect.E W) := by
    apply prb_mono
    intro ω h
    rw [hEW, hW]
    show u - kα * σ₀ ≤ -Dv ω - -(φ + u)
    linarith
  -- monotonicity of x / (x + s²) and the choice of k_β
  have hvar0 : 0 ≤ var Dv := var_nonneg Dv
  have hs2 : 0 < (u - kα * σ₀) ^ 2 := by positivity
  have hm : var Dv / (var Dv + (u - kα * σ₀) ^ 2)
      ≤ (σ₀ ^ 2 + 8 * u * S / n) / ((σ₀ ^ 2 + 8 * u * S / n) + (u - kα * σ₀) ^ 2) := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    have h1 := mul_le_mul_of_nonneg_right hvar hs2.le
    have e1 : var Dv * ((σ₀ ^ 2 + 8 * u * S / n) + (u - kα * σ₀) ^ 2)
        = var Dv * (σ₀ ^ 2 + 8 * u * S / n) + var Dv * (u - kα * σ₀) ^ 2 := by ring
    have e2 : (σ₀ ^ 2 + 8 * u * S / n) * (var Dv + (u - kα * σ₀) ^ 2)
        = var Dv * (σ₀ ^ 2 + 8 * u * S / n)
          + (σ₀ ^ 2 + 8 * u * S / n) * (u - kα * σ₀) ^ 2 := by ring
    rw [e1, e2]
    linarith
  have hβle : (σ₀ ^ 2 + 8 * u * S / n) / ((σ₀ ^ 2 + 8 * u * S / n) + (u - kα * σ₀) ^ 2)
      ≤ β := by
    rw [div_le_iff₀ (by positivity)]
    have h1 : (1 - β) / β * (σ₀ ^ 2 + 8 * u * S / n) ≤ (u - kα * σ₀) ^ 2 := by
      rw [← hkβ]; exact hkey
    have h2 : (1 - β) * (σ₀ ^ 2 + 8 * u * S / n) ≤ β * (u - kα * σ₀) ^ 2 := by
      have := mul_le_mul_of_nonneg_left h1 hβ0.le
      rwa [← mul_assoc, mul_div_cancel₀ _ hβ0.ne'] at this
    have e : (σ₀ ^ 2 + 8 * u * S / n) - β * ((σ₀ ^ 2 + 8 * u * S / n) + (u - kα * σ₀) ^ 2)
        = (1 - β) * (σ₀ ^ 2 + 8 * u * S / n) - β * (u - kα * σ₀) ^ 2 := by ring
    linarith
  calc prb (fun ω => Dv ω ≤ φ + kα * σ₀)
      ≤ prb (fun ω => u - kα * σ₀ ≤ W ω - Expect.E W) := hev
    _ ≤ var Dv / (var Dv + (u - kα * σ₀) ^ 2) := hc
    _ ≤ _ := hm
    _ ≤ β := hβle

/-! ## Proposition 10 -/

/-- **Proposition 10, the variance of the linear part.** For centred terms
`aᵢ` (reference sample), `bⱼ` and `cⱼ` (the two generated samples), pairwise
orthogonal across all indices and samples, with second moments `σ_a²`,
`σ_b²`, `σ_c²`, the normalised sum `n^{-1/2} Σᵢ (aᵢ + bᵢ - cᵢ)` has second
moment `σ_a² + σ_b² + σ_c²` at every `n`. -/
theorem linear_part_variance {n : ℕ} (hn : 0 < n) (a b c : Fin n → Ω → ℝ) {σa σb σc : ℝ}
    (haa : ∀ i j, i ≠ j → Expect.E (fun ω => a i ω * a j ω) = 0)
    (hbb : ∀ i j, i ≠ j → Expect.E (fun ω => b i ω * b j ω) = 0)
    (hcc : ∀ i j, i ≠ j → Expect.E (fun ω => c i ω * c j ω) = 0)
    (hab : ∀ i j, Expect.E (fun ω => a i ω * b j ω) = 0)
    (hac : ∀ i j, Expect.E (fun ω => a i ω * c j ω) = 0)
    (hbc : ∀ i j, Expect.E (fun ω => b i ω * c j ω) = 0)
    (ha : ∀ i, Expect.E (fun ω => a i ω ^ 2) = σa)
    (hb : ∀ i, Expect.E (fun ω => b i ω ^ 2) = σb)
    (hc : ∀ i, Expect.E (fun ω => c i ω ^ 2) = σc) :
    Expect.E (fun ω => ((1 / √(n : ℝ)) * ∑ i, (a i ω + b i ω - c i ω)) ^ 2) = σa + σb + σc := by
  classical
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  set z : Fin n → Ω → ℝ := fun i ω => a i ω + b i ω - c i ω with hz
  have hcomm : ∀ i j, Expect.E (fun ω => b i ω * a j ω) = 0 := fun i j => by
    rw [E_congr (fun ω => mul_comm (b i ω) (a j ω))]; exact hab j i
  have hcomm2 : ∀ i j, Expect.E (fun ω => c i ω * a j ω) = 0 := fun i j => by
    rw [E_congr (fun ω => mul_comm (c i ω) (a j ω))]; exact hac j i
  have hcomm3 : ∀ i j, Expect.E (fun ω => c i ω * b j ω) = 0 := fun i j => by
    rw [E_congr (fun ω => mul_comm (c i ω) (b j ω))]; exact hbc j i
  have hexp : ∀ i j, Expect.E (fun ω => z i ω * z j ω)
      = Expect.E (fun ω => a i ω * a j ω) + Expect.E (fun ω => b i ω * b j ω)
        + Expect.E (fun ω => c i ω * c j ω) := by
    intro i j
    have : ∀ ω, z i ω * z j ω = a i ω * a j ω + (a i ω * b j ω + (-(a i ω * c j ω)
        + (b i ω * a j ω + (b i ω * b j ω + (-(b i ω * c j ω) + (-(c i ω * a j ω)
          + (-(c i ω * b j ω) + c i ω * c j ω))))))) := fun ω => by simp only [hz]; ring
    rw [E_congr this]
    simp only [E_add, E_neg, hab, hac, hbc, hcomm, hcomm2, hcomm3]
    ring
  have horth : ∀ i j, i ≠ j → Expect.E (fun ω => z i ω * z j ω) = 0 := by
    intro i j hij
    rw [hexp, haa i j hij, hbb i j hij, hcc i j hij]
    ring
  have hz2 : ∀ i, Expect.E (fun ω => z i ω ^ 2) = σa + σb + σc := by
    intro i
    rw [E_congr (fun ω => sq (z i ω)), hexp, E_congr (fun ω => (sq (a i ω)).symm),
      E_congr (fun ω => (sq (b i ω)).symm), E_congr (fun ω => (sq (c i ω)).symm), ha, hb, hc]
  have hpt : ∀ ω, ((1 / √(n : ℝ)) * ∑ i, (a i ω + b i ω - c i ω)) ^ 2
      = (1 / (n : ℝ)) * (∑ i, z i ω) ^ 2 := by
    intro ω
    rw [mul_pow, div_pow, Real.sq_sqrt hn'.le, one_pow]
  rw [E_congr hpt, E_mul_left, E_sq_sum_orth z horth]
  simp only [hz2, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

open Filter Topology in
/-- **Proposition 10, Slutsky's step.** If the distribution functions of the
linear parts `L n` converge to a continuous `F` (the central limit theorem,
cited) and the remainders `R n` tend to zero in probability (the `o_P` term
of Assumption A2), then the distribution functions of `L n + R n` converge
to `F` at every point. -/
theorem slutsky {L R : ℕ → Ω → ℝ} {F : ℝ → ℝ} (hF : Continuous F)
    (hL : ∀ s, Tendsto (fun n => prb (fun ω => L n ω ≤ s)) atTop (𝓝 (F s)))
    (hR : ∀ ε > 0, Tendsto (fun n => prb (fun ω => ε < |R n ω|)) atTop (𝓝 0)) (t : ℝ) :
    Tendsto (fun n => prb (fun ω => L n ω + R n ω ≤ t)) atTop (𝓝 (F t)) := by
  rw [Metric.tendsto_atTop]
  intro δ hδ
  have hδ3 : 0 < δ / 3 := by positivity
  obtain ⟨ε, hε, hFε⟩ := Metric.continuous_iff.mp hF t (δ / 3) hδ3
  have he : 0 < ε / 2 := half_pos hε
  obtain ⟨N1, h1⟩ := Metric.tendsto_atTop.mp (hL (t + ε / 2)) (δ / 3) hδ3
  obtain ⟨N2, h2⟩ := Metric.tendsto_atTop.mp (hL (t - ε / 2)) (δ / 3) hδ3
  obtain ⟨N3, h3⟩ := Metric.tendsto_atTop.mp (hR (ε / 2) he) (δ / 3) hδ3
  refine ⟨max N1 (max N2 N3), fun n hn => ?_⟩
  have u1 := h1 n (le_trans (le_max_left _ _) hn)
  have u2 := h2 n (le_trans (le_trans (le_max_left _ _) (le_max_right _ _)) hn)
  have u3 := h3 n (le_trans (le_trans (le_max_right _ _) (le_max_right _ _)) hn)
  have f1 := hFε (t + ε / 2) (by rw [Real.dist_eq, add_sub_cancel_left, abs_of_pos he]; linarith)
  have f2 := hFε (t - ε / 2) (by
    rw [Real.dist_eq, sub_sub_cancel_left, abs_neg, abs_of_pos he]; linarith)
  have A : prb (fun ω => L n ω + R n ω ≤ t)
      ≤ prb (fun ω => L n ω ≤ t + ε / 2) + prb (fun ω => ε / 2 < |R n ω|) := by
    apply prb_le_add
    intro ω hω
    by_cases hc : ε / 2 < |R n ω|
    · exact Or.inr hc
    · left
      have := (abs_le.mp (not_lt.mp hc)).1
      linarith
  have B : prb (fun ω => L n ω ≤ t - ε / 2)
      ≤ prb (fun ω => L n ω + R n ω ≤ t) + prb (fun ω => ε / 2 < |R n ω|) := by
    apply prb_le_add
    intro ω hω
    by_cases hc : ε / 2 < |R n ω|
    · exact Or.inr hc
    · left
      have := (abs_le.mp (not_lt.mp hc)).2
      linarith
  rw [Real.dist_eq] at u1 u2 u3 f1 f2 ⊢
  rw [sub_zero] at u3
  rw [abs_lt] at u1 u2 u3 f1 f2 ⊢
  constructor <;> linarith [u1.1, u1.2, u2.1, u2.2, u3.1, u3.2, f1.1, f1.2, f2.1, f2.2]

/-- **Proposition 10, the size.** If `MDD(n) = MDD(n₀) (n₀ / n)^{1/2}`, the
difference `Δ > 0` is reached exactly at `n* = n₀ (MDD(n₀) / Δ)²`, and every
size at least `n*` resolves it. -/
theorem nstar_spec {n₀ M₀ Δ : ℝ} (hn₀ : 0 < n₀) (hM : 0 < M₀) (hΔ : 0 < Δ) :
    M₀ * √(n₀ / (n₀ * (M₀ / Δ) ^ 2)) = Δ ∧
      ∀ n : ℝ, 0 < n → (M₀ * √(n₀ / n) ≤ Δ ↔ n₀ * (M₀ / Δ) ^ 2 ≤ n) := by
  constructor
  · have : n₀ / (n₀ * (M₀ / Δ) ^ 2) = (Δ / M₀) ^ 2 := by field_simp; ring
    rw [this, Real.sqrt_sq (by positivity)]
    field_simp
  · intro n hn
    rw [← le_div_iff₀' hM, Real.sqrt_le_left (by positivity), div_le_iff₀ hn]
    constructor
    · intro h
      have : n₀ ≤ (Δ / M₀) ^ 2 * n := h
      calc n₀ * (M₀ / Δ) ^ 2 ≤ (Δ / M₀) ^ 2 * n * (M₀ / Δ) ^ 2 :=
            mul_le_mul_of_nonneg_right this (by positivity)
        _ = n := by field_simp
    · intro h
      calc n₀ = n₀ * (M₀ / Δ) ^ 2 * (Δ / M₀) ^ 2 := by field_simp
        _ ≤ n * (Δ / M₀) ^ 2 := mul_le_mul_of_nonneg_right h (by positivity)
        _ = (Δ / M₀) ^ 2 * n := mul_comm _ _

/-! ## Lemma 1 -/

/-- **Lemma 1 (i), the joint remainder.** `E (R_A - R_B)² ≤ 2 E R_A² + 2 E R_B²`. -/
theorem joint_remainder (RA RB : Ω → ℝ) :
    Expect.E (fun ω => (RA ω - RB ω) ^ 2)
      ≤ 2 * Expect.E (fun ω => RA ω ^ 2) + 2 * Expect.E (fun ω => RB ω ^ 2) := by
  rw [← E_mul_left, ← E_mul_left, ← E_add]
  apply E_mono
  intro ω
  nlinarith [sq_nonneg (RA ω + RB ω)]

/-- `|√x - √y| ≤ |x - y| / √y` for `x ≥ 0`, `y > 0`. -/
theorem abs_sqrt_sub_le {x y : ℝ} (hx : 0 ≤ x) (hy : 0 < y) :
    |√x - √y| ≤ |x - y| / √y := by
  have hsy : 0 < √y := Real.sqrt_pos.mpr hy
  rw [le_div_iff₀ hsy]
  have e : x - y = (√x - √y) * (√x + √y) := by
    rw [show (√x - √y) * (√x + √y) = √x ^ 2 - √y ^ 2 by ring, Real.sq_sqrt hx,
      Real.sq_sqrt hy.le]
  rw [e, abs_mul, abs_of_nonneg (by positivity : 0 ≤ √x + √y)]
  have : √y ≤ √x + √y := by linarith [Real.sqrt_nonneg x]
  exact mul_le_mul_of_nonneg_left this (abs_nonneg _)

/-- **Lemma 1 (ii), the error of the geometric correction.** For `a, b > 0`
and estimates `a', b' ≥ 0`:
`|(a'b')^{1/2} - (ab)^{1/2}| ≤ (a'/b)^{1/2} |b' - b| + (b/a)^{1/2} |a' - a|`. -/
theorem geo_error {a b a' b' : ℝ} (ha : 0 < a) (hb : 0 < b) (ha' : 0 ≤ a') (hb' : 0 ≤ b') :
    |√(a' * b') - √(a * b)| ≤ √(a' / b) * |b' - b| + √(b / a) * |a' - a| := by
  have e : √(a' * b') - √(a * b) = √a' * (√b' - √b) + √b * (√a' - √a) := by
    rw [Real.sqrt_mul ha', Real.sqrt_mul ha.le]
    ring
  rw [e]
  have hsa : 0 < √a := Real.sqrt_pos.mpr ha
  have hsb : 0 < √b := Real.sqrt_pos.mpr hb
  have h1 : |√a' * (√b' - √b)| ≤ √(a' / b) * |b' - b| := by
    rw [abs_mul, abs_of_nonneg (Real.sqrt_nonneg _), Real.sqrt_div' a' hb.le]
    calc √a' * |√b' - √b| ≤ √a' * (|b' - b| / √b) :=
          mul_le_mul_of_nonneg_left (abs_sqrt_sub_le hb' hb) (Real.sqrt_nonneg _)
      _ = √a' / √b * |b' - b| := by ring
  have h2 : |√b * (√a' - √a)| ≤ √(b / a) * |a' - a| := by
    rw [abs_mul, abs_of_nonneg (Real.sqrt_nonneg _), Real.sqrt_div' b ha.le]
    calc √b * |√a' - √a| ≤ √b * (|a' - a| / √a) :=
          mul_le_mul_of_nonneg_left (abs_sqrt_sub_le ha' ha) (Real.sqrt_nonneg _)
      _ = √b / √a * |a' - a| := by ring
  exact le_trans (abs_add _ _) (add_le_add h1 h2)

/-- The squared form: `(ĝ - g)² ≤ 2 (a'/b)(b' - b)² + 2 (b/a)(a' - a)²`. -/
theorem geo_error_sq {a b a' b' : ℝ} (ha : 0 < a) (hb : 0 < b) (ha' : 0 ≤ a') (hb' : 0 ≤ b') :
    (√(a' * b') - √(a * b)) ^ 2 ≤ 2 * (a' / b) * (b' - b) ^ 2 + 2 * (b / a) * (a' - a) ^ 2 := by
  have h := geo_error ha hb ha' hb'
  set p := √(a' / b) * |b' - b|
  set q := √(b / a) * |a' - a|
  have hp : p ^ 2 = a' / b * (b' - b) ^ 2 := by
    simp only [p]
    rw [mul_pow, Real.sq_sqrt (div_nonneg ha' hb.le), sq_abs]
  have hq : q ^ 2 = b / a * (a' - a) ^ 2 := by
    simp only [q]
    rw [mul_pow, Real.sq_sqrt (div_nonneg hb.le ha.le), sq_abs]
  have h0 : (√(a' * b') - √(a * b)) ^ 2 ≤ (p + q) ^ 2 := by
    rw [← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) h 2
  nlinarith [sq_nonneg (p - q)]

/-- **Lemma 1 (ii), in mean square.** If the floor estimates `A'` and `B'`
are non-negative, `E A' = a`, and `A'` is independent of `B'` at the
strength used, `E[A' (B' - b)²] = E A' · E (B' - b)²`, then
`E (ĝ - g)² ≤ 2 (a/b) E (B' - b)² + 2 (b/a) E (A' - a)²`. -/
theorem geo_error_mean_sq {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (A' B' : Ω → ℝ)
    (hA0 : ∀ ω, 0 ≤ A' ω) (hB0 : ∀ ω, 0 ≤ B' ω) (hEA : Expect.E A' = a)
    (hind : Expect.E (fun ω => A' ω * (B' ω - b) ^ 2)
      = Expect.E A' * Expect.E (fun ω => (B' ω - b) ^ 2)) :
    Expect.E (fun ω => (√(A' ω * B' ω) - √(a * b)) ^ 2)
      ≤ 2 * (a / b) * Expect.E (fun ω => (B' ω - b) ^ 2)
        + 2 * (b / a) * Expect.E (fun ω => (A' ω - a) ^ 2) := by
  have h1 := E_mono (Ω := Ω) (fun ω => geo_error_sq ha hb (hA0 ω) (hB0 ω))
  have e : ∀ ω, 2 * (A' ω / b) * (B' ω - b) ^ 2 + 2 * (b / a) * (A' ω - a) ^ 2
      = (2 / b) * (A' ω * (B' ω - b) ^ 2) + (2 * (b / a)) * (A' ω - a) ^ 2 := fun ω => by
    ring
  rw [E_congr e, E_add, E_mul_left, E_mul_left, hind, hEA] at h1
  calc Expect.E (fun ω => (√(A' ω * B' ω) - √(a * b)) ^ 2)
      ≤ 2 / b * (a * Expect.E (fun ω => (B' ω - b) ^ 2))
        + 2 * (b / a) * Expect.E (fun ω => (A' ω - a) ^ 2) := h1
    _ = 2 * (a / b) * Expect.E (fun ω => (B' ω - b) ^ 2)
        + 2 * (b / a) * Expect.E (fun ω => (A' ω - a) ^ 2) := by ring

/-! ## Proposition 11: sensitivity of the prescription -/

/-- **Proposition 11, the constant.** As a function of `log C`, the log of
`n† = (C / f)^d` has derivative `d`. -/
theorem inversion_deriv_logC {f d : ℝ} (hf : 0 < f) (u : ℝ) :
    HasDerivAt (fun u => Real.log ((Real.exp u / f) ^ d)) d u := by
  have h : (fun u => Real.log ((Real.exp u / f) ^ d)) = fun u => d * (u - Real.log f) := by
    funext u
    rw [Real.log_rpow (div_pos (Real.exp_pos u) hf), Real.log_div (Real.exp_pos u).ne' hf.ne',
      Real.log_exp]
  rw [h]
  simpa using ((hasDerivAt_id u).sub_const (Real.log f)).const_mul d

/-- **Proposition 11, the exponent.** As a function of `d`, the log of
`n† = (C / f)^d` has derivative `log (C / f)`. -/
theorem inversion_deriv_exponent {C f : ℝ} (hC : 0 < C) (hf : 0 < f) (d : ℝ) :
    HasDerivAt (fun d => Real.log ((C / f) ^ d)) (Real.log (C / f)) d := by
  have h : (fun d => Real.log ((C / f) ^ d)) = fun d => d * Real.log (C / f) := by
    funext d
    exact Real.log_rpow (div_pos hC hf) d
  rw [h]
  simpa using (hasDerivAt_id d).mul_const (Real.log (C / f))

/-- **Proposition 11, the elasticity.** `log (C / f) = log n† / d` for
`d ≠ 0`. -/
theorem inversion_log_ratio {C f d : ℝ} (hC : 0 < C) (hf : 0 < f) (hd : d ≠ 0) :
    Real.log (C / f) = Real.log ((C / f) ^ d) / d := by
  rw [Real.log_rpow (div_pos hC hf), mul_div_cancel_left₀ _ hd]

end Design
end CertgenBridge
