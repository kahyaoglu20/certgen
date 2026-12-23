import BridgeExpectation
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Topology.MetricSpace.Pseudo.Lemmas
import Mathlib.Topology.Instances.Real
import Mathlib.Data.Nat.Lattice
import Mathlib.Order.Filter.Prod

/-!
# Designing a comparison (Propositions 8, 10 and 11, Lemma 1)

* **Proposition 8, level** (`mds_level`): the test that rejects when
  `D² > φ₂(n) + k_α σ₀`, with `k_α² = (1 - α)/α`, has level `α`, by
  Cantelli's inequality. Its constants make it distribution-free.
* **Proposition 8, power** (`mds_power`): against a translation with
  `E D²_v = φ₂(n) + ‖v‖²` and `Var D²_v ≤ σ₀² + 8 ‖v‖² ‖Σ‖ / n`
  (Proposition 4 with `v'Σv ≤ ‖Σ‖ ‖v‖²`), the power is at least `1 - β`
  once `‖v‖² ≥ MDS(n)²`.
* **Section 4.2** (`mdsSq_bounds`, `mds_little_o`): `MDS² ≤ (2k_α + k_β) σ₀
  + 8 k_β² ‖Σ‖ / n`, so `σ₀ = o(n^{-1/2})`, the case `P = Q` of the theorem
  of del Barrio and Loubes (cited), gives `MDS = o(n^{-1/4})`.
* **Proposition 10 (i)** (`linear_part_variance`, `slutsky`): the variance of
  the linear part of the difference of two corrected distances is `σ²_AB`
  for every `n`, and a linear part with a continuous limit law plus a
  remainder that vanishes in probability has the same limit law (Slutsky's
  step, applied to the expansion of Assumption A2). The central limit
  theorem for the linear part, a sum of independent terms, is cited and
  enters `slutsky` as a hypothesis.
* **Proposition 10 (ii)** (`abs_rms_add_sub_le`, `rms_tendsto`,
  `mdd_ratio_tendsto`, `mdd_ratio_tendsto_fixed`, `nstar_mul_sq_tendsto`,
  `nstar_ratio_tendsto`, `nstar_ratio_tendsto_fixed`, and the algebra
  `nstar_spec`): with a remainder that is `o(n^{-1/2})` in `L²`,
  `n^{1/2} sd(Δ̃) → σ_AB` (Minkowski's inequality); if `σ_AB > 0`, the
  extrapolated minimum detectable difference has ratio tending to one as
  `n₀` and `n` grow together, and to the relative error of the pilot for a
  fixed `n₀`; the smallest size `n*(Δ)` at which the minimum detectable
  difference reaches `Δ` satisfies `n*(Δ) Δ² → k² σ²_AB` as `Δ → 0⁺`, and
  eq. (4) holds as `n₀ → ∞` and `Δ → 0⁺` together.
* **Lemma 1** (`joint_remainder`, `geo_error`, `geo_error_sq`,
  `geo_error_mean_sq`, `sd_tendsto_of_var`): the joint remainder from the two
  marginal ones, the error of the estimated geometric correction, and on a
  finite space the step from the cited limit `n Var Δ̃ → v` to the hypothesis
  of Proposition 10 (ii). The order of the floors (Fournier and Guillin,
  2015, and a covering bound), the theorem of del Barrio and Loubes (2019)
  and the limit of Sommerfeld and Munk (2018) with the delta method are
  cited. Part (iv), for laws on a bounded set, is in
  `BridgeConcentration.lean`.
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

/-- The squared minimum detectable shift of Proposition 8,
`MDS² = b + (b² - (k_α² - k_β²) σ₀²)^{1/2}` with `b = k_α σ₀ + 4 k_β² S / n`
(the left side of the hypothesis `hu` of `mds_power`). -/
noncomputable def mdsSq (kα kβ σ₀ S n : ℝ) : ℝ :=
  (kα * σ₀ + 4 * kβ ^ 2 * S / n)
    + √((kα * σ₀ + 4 * kβ ^ 2 * S / n) ^ 2 - (kα ^ 2 - kβ ^ 2) * σ₀ ^ 2)

/-- `0 ≤ MDS² ≤ (2k_α + k_β) σ₀ + 8 k_β² S / n`. -/
theorem mdsSq_bounds {kα kβ σ₀ S n : ℝ} (hkα : 0 ≤ kα) (hkβ : 0 ≤ kβ) (hσ₀ : 0 ≤ σ₀)
    (hS : 0 ≤ S) (hn : 0 < n) :
    0 ≤ mdsSq kα kβ σ₀ S n ∧ mdsSq kα kβ σ₀ S n ≤ (2 * kα + kβ) * σ₀ + 8 * kβ ^ 2 * S / n := by
  obtain ⟨b, hb⟩ : ∃ b, b = kα * σ₀ + 4 * kβ ^ 2 * S / n := ⟨_, rfl⟩
  have hb0 : 0 ≤ b := by rw [hb]; positivity
  have hr : √(b ^ 2 - (kα ^ 2 - kβ ^ 2) * σ₀ ^ 2) ≤ b + kβ * σ₀ := by
    rw [Real.sqrt_le_left (by positivity)]
    nlinarith [mul_nonneg hb0 (mul_nonneg hkβ hσ₀), sq_nonneg (kα * σ₀)]
  have e : 2 * b + kβ * σ₀ = (2 * kα + kβ) * σ₀ + 8 * kβ ^ 2 * S / n := by
    rw [hb]
    ring
  unfold mdsSq
  rw [← hb]
  exact ⟨add_nonneg hb0 (Real.sqrt_nonneg _), by linarith⟩

open Filter Topology in
/-- **Section 4.2, the order of the minimum detectable shift.** If
`n^{1/2} σ₀(n) → 0`, that is `σ₀² = o(1/n)` (under `P = Q` the potentials of
the theorem of del Barrio and Loubes are constant and the linear part
vanishes; cited), then `n^{1/4} MDS(n) → 0`: `MDS = o(n^{-1/4})`. -/
theorem mds_little_o {kα kβ S : ℝ} (hkα : 0 ≤ kα) (hkβ : 0 ≤ kβ) (hS : 0 ≤ S)
    {σ₀ : ℕ → ℝ} (hσ₀ : ∀ n, 0 ≤ σ₀ n)
    (h : Tendsto (fun n : ℕ => √(n : ℝ) * σ₀ n) atTop (𝓝 0)) :
    Tendsto (fun n : ℕ => (n : ℝ) ^ (1 / 4 : ℝ) * √(mdsSq kα kβ (σ₀ n) S n)) atTop (𝓝 0) := by
  have hinv : Tendsto (fun n : ℕ => √((n : ℝ)⁻¹)) atTop (𝓝 0) := by
    have := (Real.continuous_sqrt.tendsto 0).comp tendsto_inverse_atTop_nhds_zero_nat
    rwa [Real.sqrt_zero] at this
  have hlim : Tendsto (fun n : ℕ => (2 * kα + kβ) * (√(n : ℝ) * σ₀ n)
      + 8 * kβ ^ 2 * S * √((n : ℝ)⁻¹)) atTop (𝓝 0) := by
    have := (h.const_mul (2 * kα + kβ)).add (hinv.const_mul (8 * kβ ^ 2 * S))
    simpa using this
  have h1 : Tendsto (fun n : ℕ => √(n : ℝ) * mdsSq kα kβ (σ₀ n) S n) atTop (𝓝 0) := by
    refine squeeze_zero' ?_ ?_ hlim
    · filter_upwards [eventually_ge_atTop 1] with n hn
      exact mul_nonneg (Real.sqrt_nonneg _)
        (mdsSq_bounds hkα hkβ (hσ₀ n) hS (Nat.cast_pos.mpr hn)).1
    · filter_upwards [eventually_ge_atTop 1] with n hn
      have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
      have hsn : 0 < √(n : ℝ) := Real.sqrt_pos.mpr hnpos
      have hb := (mdsSq_bounds hkα hkβ (hσ₀ n) hS hnpos).2
      have e : √(n : ℝ) * (8 * kβ ^ 2 * S / n) = 8 * kβ ^ 2 * S * √((n : ℝ)⁻¹) := by
        rw [Real.sqrt_inv]
        have hsn' : √(n : ℝ) ≠ 0 := hsn.ne'
        have hnn : √(n : ℝ) * √(n : ℝ) = n := Real.mul_self_sqrt hnpos.le
        field_simp
        linear_combination (8 * kβ ^ 2 * S) * hnn
      calc √(n : ℝ) * mdsSq kα kβ (σ₀ n) S n
          ≤ √(n : ℝ) * ((2 * kα + kβ) * σ₀ n + 8 * kβ ^ 2 * S / n) :=
            mul_le_mul_of_nonneg_left hb hsn.le
        _ = (2 * kα + kβ) * (√(n : ℝ) * σ₀ n) + √(n : ℝ) * (8 * kβ ^ 2 * S / n) := by ring
        _ = _ := by rw [e]
  have h2 := (Real.continuous_sqrt.tendsto 0).comp h1
  rw [Real.sqrt_zero] at h2
  refine h2.congr (fun n => ?_)
  have hq : √(√(n : ℝ)) = (n : ℝ) ^ (1 / 4 : ℝ) := by
    rw [Real.sqrt_eq_rpow, Real.sqrt_eq_rpow, ← Real.rpow_mul (Nat.cast_nonneg n)]
    norm_num
  simp only [Function.comp]
  rw [Real.sqrt_mul (Real.sqrt_nonneg _), hq]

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
to `F` at every point. Each size has a probability space `Ω n` of its own, so
that finite spaces are models. -/
theorem slutsky {Ω : ℕ → Type*} [∀ n, Expectation ℝ (Ω n)]
    {L R : (n : ℕ) → Ω n → ℝ} {F : ℝ → ℝ} (hF : Continuous F)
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

/-- **Proposition 10, the algebra of eq. (4).** If `MDD(n) = MDD(n₀) (n₀ / n)^{1/2}`
exactly, the difference `Δ > 0` is reached at `n* = n₀ (MDD(n₀) / Δ)²`, and every
size at least `n*` resolves it; the limits of Proposition 10 (ii) below
quantify the error when the rate holds only asymptotically. -/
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

/-! ## Proposition 10 (ii): the limits of the rule -/

section Limits

open Filter Topology

/-- Minkowski's step: the root mean square of `L + R` differs from that of
`L` by at most that of `R`. -/
theorem abs_rms_add_sub_le (L R : Ω → ℝ) :
    |√(Expect.E (fun ω => (L ω + R ω) ^ 2)) - √(Expect.E (fun ω => L ω ^ 2))|
      ≤ √(Expect.E (fun ω => R ω ^ 2)) := by
  have hup := sqrt_E_add_sq_le (Ω := Ω) L R
  have hlow : √(Expect.E (fun ω => L ω ^ 2))
      ≤ √(Expect.E (fun ω => (L ω + R ω) ^ 2)) + √(Expect.E (fun ω => R ω ^ 2)) := by
    have h := sqrt_E_add_sq_le (Ω := Ω) (fun ω => L ω + R ω) (fun ω => -R ω)
    have e1 : Expect.E (fun ω => (L ω + R ω + -R ω) ^ 2) = Expect.E (fun ω => L ω ^ 2) :=
      E_congr (fun ω => by ring)
    have e2 : Expect.E (fun ω => (-R ω) ^ 2) = Expect.E (fun ω => R ω ^ 2) :=
      E_congr (fun ω => by ring)
    rw [e1, e2] at h
    exact h
  rw [abs_le]
  constructor <;> linarith

/-- **Proposition 10 (ii), the standard deviation.** If the centred
difference at size `n` is `L n + R n`, with a linear part of variance
`E (L n)² = σ² / n` (`linear_part_variance`) and a remainder that is
`o(n^{-1/2})` in `L²`, then `n^{1/2} sd(Δ̃) → σ`. -/
theorem rms_tendsto {Ω : ℕ → Type*} [∀ n, Expectation ℝ (Ω n)]
    {σ : ℝ} (hσ : 0 ≤ σ) (L R : (n : ℕ) → Ω n → ℝ)
    (hL : ∀ᶠ n : ℕ in atTop, (n : ℝ) * Expect.E (fun ω => L n ω ^ 2) = σ ^ 2)
    (hR : Tendsto (fun n : ℕ => (n : ℝ) * Expect.E (fun ω => R n ω ^ 2)) atTop (𝓝 0)) :
    Tendsto (fun n : ℕ => √(n : ℝ) * √(Expect.E (fun ω => (L n ω + R n ω) ^ 2))) atTop (𝓝 σ) := by
  have hg : Tendsto (fun n : ℕ => √((n : ℝ) * Expect.E (fun ω => R n ω ^ 2))) atTop (𝓝 0) := by
    have := (Real.continuous_sqrt.tendsto 0).comp hR
    rwa [Real.sqrt_zero] at this
  rw [tendsto_iff_norm_sub_tendsto_zero]
  refine squeeze_zero' (Eventually.of_forall (fun n => norm_nonneg _)) ?_ hg
  filter_upwards [hL] with n hn
  have hn0 : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  have hσ' : σ = √(n : ℝ) * √(Expect.E (fun ω => L n ω ^ 2)) := by
    rw [← Real.sqrt_mul hn0, hn, Real.sqrt_sq hσ]
  rw [Real.norm_eq_abs, hσ', ← mul_sub, abs_mul, abs_of_nonneg (Real.sqrt_nonneg _),
    Real.sqrt_mul hn0]
  exact mul_le_mul_of_nonneg_left (abs_rms_add_sub_le (L n) (R n)) (Real.sqrt_nonneg _)

/-- The ratio of the minimum detectable difference to its extrapolation
from `n₀`, `k s(n) / (k s(n₀) (n₀ / n)^{1/2})`, is
`n^{1/2} s(n) / (n₀^{1/2} s(n₀))`. -/
theorem mdd_ratio_eq {n₀ n : ℕ} {s₀ s₁ k : ℝ} (hk : k ≠ 0) (h0 : 0 < √(n₀ : ℝ) * s₀)
    (hn : 1 ≤ n) :
    k * s₁ / (k * s₀ * √((n₀ : ℝ) / n)) = √(n : ℝ) * s₁ / (√(n₀ : ℝ) * s₀) := by
  have hsn₀ : 0 < √(n₀ : ℝ) := by
    rcases eq_or_lt_of_le (Real.sqrt_nonneg (n₀ : ℝ)) with h | h
    · rw [← h, zero_mul] at h0
      exact absurd h0 (lt_irrefl 0)
    · exact h
  have hs₀ : 0 < s₀ := by nlinarith
  have hsn : 0 < √(n : ℝ) := Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn)
  rw [Real.sqrt_div' _ (Nat.cast_nonneg n)]
  field_simp
  ring

/-- **Proposition 10 (ii), the extrapolation.** If `n^{1/2} s(n) → σ > 0`,
with `s(n)` the standard deviation of `Δ̃` at size `n` and
`MDD(n) = k s(n)`, `k ≠ 0`, then `MDD(n) / (MDD(n₀) (n₀ / n)^{1/2}) → 1` as
`n₀` and `n` tend to infinity together. -/
theorem mdd_ratio_tendsto {s : ℕ → ℝ} {σ k : ℝ} (hσ : 0 < σ) (hk : k ≠ 0)
    (hs : Tendsto (fun n : ℕ => √(n : ℝ) * s n) atTop (𝓝 σ)) :
    Tendsto (fun p : ℕ × ℕ => k * s p.2 / (k * s p.1 * √((p.1 : ℝ) / p.2)))
      (atTop ×ˢ atTop) (𝓝 1) := by
  have h1 : Tendsto (fun p : ℕ × ℕ => √(p.2 : ℝ) * s p.2) (atTop ×ˢ atTop) (𝓝 σ) :=
    hs.comp tendsto_snd
  have h0 : Tendsto (fun p : ℕ × ℕ => √(p.1 : ℝ) * s p.1) (atTop ×ˢ atTop) (𝓝 σ) :=
    hs.comp tendsto_fst
  have hq := h1.div h0 hσ.ne'
  rw [div_self hσ.ne'] at hq
  refine hq.congr' ?_
  have hpos : ∀ᶠ p : ℕ × ℕ in atTop ×ˢ atTop, 0 < √(p.1 : ℝ) * s p.1 :=
    h0.eventually (lt_mem_nhds hσ)
  have hn1 : ∀ᶠ p : ℕ × ℕ in atTop ×ˢ atTop, 1 ≤ p.2 :=
    tendsto_snd.eventually (eventually_ge_atTop 1)
  filter_upwards [hpos, hn1] with p hp hp2
  exact (mdd_ratio_eq hk hp hp2).symm

/-- **Proposition 10 (ii), a fixed pilot.** For a fixed `n₀` the ratio of
`mdd_ratio_tendsto` tends to `σ / (n₀^{1/2} s(n₀))`, the relative error of
the pilot's standard deviation. -/
theorem mdd_ratio_tendsto_fixed {s : ℕ → ℝ} {σ k : ℝ} (hk : k ≠ 0)
    (hs : Tendsto (fun n : ℕ => √(n : ℝ) * s n) atTop (𝓝 σ)) {n₀ : ℕ}
    (h0 : 0 < √(n₀ : ℝ) * s n₀) :
    Tendsto (fun n : ℕ => k * s n / (k * s n₀ * √((n₀ : ℝ) / n))) atTop
      (𝓝 (σ / (√(n₀ : ℝ) * s n₀))) := by
  refine (hs.div_const _).congr' ?_
  filter_upwards [eventually_ge_atTop 1] with n hn
  exact (mdd_ratio_eq hk h0 hn).symm

/-- The smallest size `n ≥ 1` at which `m n ≤ Δ`, zero if there is none:
with `m = MDD`, the size `n*(Δ)` of Proposition 10. -/
noncomputable def nstar (m : ℕ → ℝ) (Δ : ℝ) : ℕ := sInf {n : ℕ | 1 ≤ n ∧ m n ≤ Δ}

theorem nstar_mem {m : ℕ → ℝ} {Δ : ℝ} (h : ∃ n, 1 ≤ n ∧ m n ≤ Δ) :
    1 ≤ nstar m Δ ∧ m (nstar m Δ) ≤ Δ :=
  Nat.sInf_mem h

theorem not_lt_nstar {m : ℕ → ℝ} {Δ : ℝ} {i : ℕ} (hi : i < nstar m Δ) : ¬ (1 ≤ i ∧ m i ≤ Δ) :=
  Nat.not_mem_of_lt_sInf hi

theorem sq_lt_sq_of_lt {a b : ℝ} (ha : 0 ≤ a) (hab : a < b) : a ^ 2 < b ^ 2 := by
  nlinarith

/-- **Proposition 10 (ii), the size.** Let `m n > 0` for every `n ≥ 1` and
`n^{1/2} m(n) → c > 0` (for `m = MDD = k sd(Δ̃)`, `c = k σ_AB`). Then the
smallest size `n*(Δ)` with `m(n*) ≤ Δ` satisfies `n*(Δ) Δ² → c²` as
`Δ → 0⁺`. -/
theorem nstar_mul_sq_tendsto {m : ℕ → ℝ} {c : ℝ} (hc : 0 < c) (hm : ∀ n, 1 ≤ n → 0 < m n)
    (hlim : Tendsto (fun n : ℕ => √(n : ℝ) * m n) atTop (𝓝 c)) :
    Tendsto (fun Δ => (nstar m Δ : ℝ) * Δ ^ 2) (𝓝[>] 0) (𝓝 (c ^ 2)) := by
  have hb : Tendsto (fun n : ℕ => (n : ℝ) * m n ^ 2) atTop (𝓝 (c ^ 2)) := by
    refine (hlim.pow 2).congr (fun n => ?_)
    rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg n)]
  rw [Metric.tendsto_nhdsWithin_nhds]
  intro ε hε
  set ε' := min (ε / 2) (c ^ 2 / 2) with hε'
  have hε'pos : 0 < ε' := lt_min (by linarith) (by positivity)
  have hε'le : ε' ≤ ε / 2 := min_le_left _ _
  obtain ⟨N₀, hN₀⟩ := Metric.tendsto_atTop.mp hb ε' hε'pos
  set N := max N₀ 1 with hN
  have hN1 : 1 ≤ N := le_max_right _ _
  have hNb : ∀ n, N ≤ n → |(n : ℝ) * m n ^ 2 - c ^ 2| < ε' := fun n hn => by
    have := hN₀ n (le_trans (le_max_left _ _) hn)
    rwa [Real.dist_eq] at this
  -- a positive lower bound of `n m(n)²` on `1 ≤ n ≤ N`
  obtain ⟨j, hj, hjmin⟩ := Finset.exists_min_image (Finset.Icc 1 N)
    (fun n : ℕ => (n : ℝ) * m n ^ 2) ⟨1, Finset.mem_Icc.mpr ⟨le_refl 1, hN1⟩⟩
  have hj1 : 1 ≤ j := (Finset.mem_Icc.mp hj).1
  have hβ₀ : 0 < (j : ℝ) * m j ^ 2 :=
    mul_pos (Nat.cast_pos.mpr hj1) (pow_pos (hm j hj1) 2)
  set τ := min ((j : ℝ) * m j ^ 2 / (N + 1)) (ε / 2) with hτ
  have hτpos : 0 < τ := lt_min (by positivity) (by linarith)
  refine ⟨√τ, Real.sqrt_pos.mpr hτpos, fun {Δ} hΔ hdist => ?_⟩
  have hΔ0 : 0 < Δ := hΔ
  rw [Real.dist_eq, sub_zero, abs_of_pos hΔ0] at hdist
  have hΔ2 : Δ ^ 2 < τ := by
    have := sq_lt_sq_of_lt hΔ0.le hdist
    rwa [Real.sq_sqrt hτpos.le] at this
  have hΔ2a : Δ ^ 2 < (j : ℝ) * m j ^ 2 / (N + 1) := lt_of_lt_of_le hΔ2 (min_le_left _ _)
  have hΔ2b : Δ ^ 2 < ε / 2 := lt_of_lt_of_le hΔ2 (min_le_right _ _)
  -- some size reaches `Δ`
  have hne : ∃ n, 1 ≤ n ∧ m n ≤ Δ := by
    obtain ⟨K, hK⟩ := exists_nat_gt ((c ^ 2 + ε') / Δ ^ 2)
    refine ⟨max K N, le_trans hN1 (le_max_right _ _), ?_⟩
    have hnN : N ≤ max K N := le_max_right _ _
    have hn1 : 1 ≤ max K N := le_trans hN1 hnN
    have hnpos : (0 : ℝ) < (max K N : ℕ) := Nat.cast_pos.mpr hn1
    have hb' := (abs_lt.mp (hNb _ hnN)).2
    have hKn : (c ^ 2 + ε') / Δ ^ 2 < ((max K N : ℕ) : ℝ) :=
      lt_of_lt_of_le hK (by exact_mod_cast le_max_left K N)
    rw [div_lt_iff₀ (by positivity)] at hKn
    have h1 : ((max K N : ℕ) : ℝ) * m (max K N) ^ 2 < (max K N : ℕ) * Δ ^ 2 := by linarith
    have h2 : m (max K N) ^ 2 < Δ ^ 2 := lt_of_mul_lt_mul_left h1 hnpos.le
    by_contra hcon
    push_neg at hcon
    have := sq_lt_sq_of_lt hΔ0.le hcon
    linarith
  obtain ⟨hs1, hsΔ⟩ := nstar_mem hne
  set ns := nstar m Δ with hns
  have hsq : m ns ^ 2 ≤ Δ ^ 2 := pow_le_pow_left₀ (hm ns hs1).le hsΔ 2
  have hlow : (ns : ℝ) * m ns ^ 2 ≤ ns * Δ ^ 2 :=
    mul_le_mul_of_nonneg_left hsq (Nat.cast_nonneg _)
  -- `n*` exceeds `N`
  have hsN : N + 1 ≤ ns := by
    by_contra hcon
    push_neg at hcon
    have hle : ns ≤ N := Nat.lt_succ_iff.mp hcon
    have h1 := hjmin ns (Finset.mem_Icc.mpr ⟨hs1, hle⟩)
    have h2 : (ns : ℝ) ≤ N := by exact_mod_cast hle
    have h3 : (ns : ℝ) * Δ ^ 2 < (j : ℝ) * m j ^ 2 := by
      calc (ns : ℝ) * Δ ^ 2 ≤ (N + 1) * Δ ^ 2 :=
            mul_le_mul_of_nonneg_right (by linarith) (sq_nonneg _)
        _ < (N + 1) * ((j : ℝ) * m j ^ 2 / (N + 1)) :=
            mul_lt_mul_of_pos_left hΔ2a (by positivity)
        _ = (j : ℝ) * m j ^ 2 := by field_simp
    linarith
  -- the lower bound
  have hL : c ^ 2 - ε' < ns * Δ ^ 2 := by
    have := (abs_lt.mp (hNb ns (by omega))).1
    linarith
  -- the upper bound: the size before `n*` does not reach `Δ`
  obtain ⟨i, hi⟩ : ∃ i, ns = i + 1 := ⟨ns - 1, by omega⟩
  have hiN : N ≤ i := by omega
  have hi1 : 1 ≤ i := le_trans hN1 hiN
  have hnot := not_lt_nstar (m := m) (Δ := Δ) (i := i) (by rw [← hns, hi]; omega)
  have hmi : Δ < m i := by
    by_contra h
    push_neg at h
    exact hnot ⟨hi1, h⟩
  have hbi : (i : ℝ) * Δ ^ 2 < i * m i ^ 2 :=
    mul_lt_mul_of_pos_left (sq_lt_sq_of_lt hΔ0.le hmi) (Nat.cast_pos.mpr hi1)
  have hU := (abs_lt.mp (hNb i hiN)).2
  have hsplit : (ns : ℝ) * Δ ^ 2 = i * Δ ^ 2 + Δ ^ 2 := by
    rw [hi]
    push_cast
    ring
  rw [Real.dist_eq, abs_lt]
  constructor <;> linarith

/-- **Proposition 10 (ii), eq. (4).** Under the hypotheses of
`nstar_mul_sq_tendsto`, `n*(Δ) / (n₀ (m(n₀) / Δ)²) → 1` as `n₀ → ∞` and
`Δ → 0⁺` together. -/
theorem nstar_ratio_tendsto {m : ℕ → ℝ} {c : ℝ} (hc : 0 < c) (hm : ∀ n, 1 ≤ n → 0 < m n)
    (hlim : Tendsto (fun n : ℕ => √(n : ℝ) * m n) atTop (𝓝 c)) :
    Tendsto (fun p : ℕ × ℝ => (nstar m p.2 : ℝ) / (p.1 * (m p.1 / p.2) ^ 2))
      (atTop ×ˢ 𝓝[>] 0) (𝓝 1) := by
  have hb : Tendsto (fun n : ℕ => (n : ℝ) * m n ^ 2) atTop (𝓝 (c ^ 2)) := by
    refine (hlim.pow 2).congr (fun n => ?_)
    rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg n)]
  have hc2 : c ^ 2 ≠ 0 := by positivity
  have hq := ((nstar_mul_sq_tendsto hc hm hlim).comp tendsto_snd).div (hb.comp tendsto_fst) hc2
  rw [div_self hc2] at hq
  refine hq.congr' ?_
  have hn1 : ∀ᶠ p : ℕ × ℝ in atTop ×ˢ 𝓝[>] 0, 1 ≤ p.1 :=
    tendsto_fst.eventually (eventually_ge_atTop 1)
  have hΔ : ∀ᶠ p : ℕ × ℝ in atTop ×ˢ 𝓝[>] 0, 0 < p.2 :=
    tendsto_snd.eventually self_mem_nhdsWithin
  filter_upwards [hn1, hΔ] with p hp1 hp2
  have hmp := hm p.1 hp1
  have hnp : (0 : ℝ) < p.1 := Nat.cast_pos.mpr hp1
  have hp2' : p.2 ≠ 0 := hp2.ne'
  field_simp

/-- **Proposition 10 (ii), eq. (4) with a fixed pilot**: for a fixed `n₀`,
the ratio tends to `c² / (n₀ m(n₀)²)`, the squared relative error of the
pilot. -/
theorem nstar_ratio_tendsto_fixed {m : ℕ → ℝ} {c : ℝ} (hc : 0 < c)
    (hm : ∀ n, 1 ≤ n → 0 < m n) (hlim : Tendsto (fun n : ℕ => √(n : ℝ) * m n) atTop (𝓝 c))
    {n₀ : ℕ} (hn₀ : 1 ≤ n₀) :
    Tendsto (fun Δ => (nstar m Δ : ℝ) / (n₀ * (m n₀ / Δ) ^ 2)) (𝓝[>] 0)
      (𝓝 (c ^ 2 / (n₀ * m n₀ ^ 2))) := by
  refine ((nstar_mul_sq_tendsto hc hm hlim).div_const _).congr' ?_
  filter_upwards [self_mem_nhdsWithin] with Δ hΔ
  have hΔ0 : (0 : ℝ) < Δ := hΔ
  have hmp := hm n₀ hn₀
  have hnp : (0 : ℝ) < n₀ := Nat.cast_pos.mpr hn₀
  field_simp

end Limits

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

open Filter Topology in
/-- **Lemma 1 (iii), the step to Proposition 10 (ii).** On a finite space the
limit `n Var Δ̃ → v` is cited: the directional Hadamard derivative of `W₂²`
in the frequencies (Sommerfeld and Munk 2018, Theorem 4), the delta method
and the uniform integrability of `n (Δ̃ - E Δ̃)²` (on a finite space `W₂²` is
Lipschitz in the frequencies). It gives `n^{1/2} sd(Δ̃) → v^{1/2}`, the
hypothesis of `mdd_ratio_tendsto`, `nstar_mul_sq_tendsto` and
`nstar_ratio_tendsto`, which then hold when `v > 0`. -/
theorem sd_tendsto_of_var {Ω : ℕ → Type*} [∀ n, Expectation ℝ (Ω n)]
    {v : ℝ} (D : (n : ℕ) → Ω n → ℝ)
    (hv : Tendsto (fun n : ℕ => (n : ℝ) * var (D n)) atTop (𝓝 v)) :
    Tendsto (fun n : ℕ => √(n : ℝ) * √(var (D n))) atTop (𝓝 √v) := by
  refine ((Real.continuous_sqrt.tendsto v).comp hv).congr (fun n => ?_)
  simp only [Function.comp]
  rw [Real.sqrt_mul (Nat.cast_nonneg n)]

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
