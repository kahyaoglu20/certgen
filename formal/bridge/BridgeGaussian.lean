import Bridge
import Mathlib.Probability.Distributions.Gaussian
import Mathlib.Probability.CDF
import Mathlib.Topology.Order.LeftRightLim
import Mathlib.MeasureTheory.Measure.Stieltjes

/-!
# The Gaussian law is a model of the quantile interface

`CertgenFormal/Quantile.lean` proves the power algebra of the two-sided
z-test for any symmetric distribution function with a quantile function
that inverts it and is monotone on the open unit interval (`SymCdf`). The
paper's test uses Gaussian quantiles. This file discharges the interface for
the standard Gaussian law of Mathlib (`ProbabilityTheory.gaussianReal 0 1`),
so the minimum-detectable-difference formula, the fifty-percent power of the
two-standard-deviation rule and the severity bounds hold for the Gaussian
z-test itself (`symCdfGaussian`).

* `Phi` is the distribution function `ProbabilityTheory.cdf` of the law.
  Symmetry comes from the invariance of the law under `x ↦ -x`
  (`gaussianReal_map_const_mul` with `c = -1`) and the absence of atoms.
* The quantile is the left-continuous inverse
  `zq t = sInf {x | t ≤ Phi x}`. On `(0, 1)` the set is a closed half-line
  (`Phi` is continuous, because the law has no atoms), bounded below
  (`Phi → 0` at `-∞`) and nonempty (`Phi → 1` at `+∞`), so its infimum
  belongs to it and `Phi (zq t) = t` by continuity from the left.
* The median is zero because `Phi 0 = 1/2` by symmetry and `Phi x < 1/2`
  for `x < 0`, the law charging every open interval (its density is
  positive).

Every theorem is pinned below by `#guard_msgs`.
-/

open MeasureTheory ProbabilityTheory Set Filter Topology

namespace CertgenBridge
namespace Gaussian

/-- The standard Gaussian law on `ℝ`. -/
noncomputable abbrev gam : Measure ℝ := gaussianReal 0 1

/-- Its distribution function. -/
noncomputable abbrev Phi : ℝ → ℝ := cdf gam

theorem Phi_eq (x : ℝ) : Phi x = (gam (Iic x)).toReal := cdf_eq_toReal gam x

theorem Phi_mono : Monotone Phi := monotone_cdf gam

theorem gam_singleton (x : ℝ) : gam {x} = 0 :=
  gaussianReal_absolutelyContinuous 0 one_ne_zero Real.volume_singleton

theorem gam_map_neg : gam.map (fun x => -x) = gam := by
  have h := gaussianReal_map_const_mul (μ := (0 : ℝ)) (v := (1 : NNReal)) (-1)
  have e1 : ((-1 : ℝ) * ·) = (fun x : ℝ => -x) := by
    funext x
    ring
  have e2 : (⟨(-1 : ℝ) ^ 2, sq_nonneg _⟩ : NNReal) * 1 = 1 := by
    ext
    simp
  rw [e1, e2, mul_zero] at h
  exact h

theorem gam_Iic_neg (x : ℝ) : gam (Iic (-x)) = gam (Ici x) := by
  conv_lhs => rw [← gam_map_neg]
  rw [Measure.map_apply measurable_neg measurableSet_Iic]
  congr 1
  ext y
  simp [neg_le_neg_iff]

/-- **Symmetry of the Gaussian distribution function.** -/
theorem Phi_symm (x : ℝ) : Phi (-x) = 1 - Phi x := by
  rw [Phi_eq, Phi_eq, gam_Iic_neg]
  have h1 : gam (Ici x) = 1 - gam (Iio x) := by
    rw [← compl_Iio, prob_compl_eq_one_sub measurableSet_Iio]
  have h2 : gam (Iio x) = gam (Iic x) := measure_congr (Iio_ae_eq_Iic' (gam_singleton x))
  rw [h1, h2, ENNReal.toReal_sub_of_le prob_le_one ENNReal.one_ne_top, ENNReal.one_toReal]

/-- **Continuity of the Gaussian distribution function**, from the absence
of atoms. -/
theorem Phi_continuous : Continuous Phi := by
  rw [continuous_iff_continuousAt]
  intro x
  rw [Phi_mono.continuousAt_iff_leftLim_eq_rightLim, StieltjesFunction.rightLim_eq]
  have hs := StieltjesFunction.measure_singleton (cdf gam) x
  rw [measure_cdf, gam_singleton] at hs
  have hle : Function.leftLim Phi x ≤ Phi x := Phi_mono.leftLim_le le_rfl
  have h0 : Phi x - Function.leftLim Phi x ≤ 0 := ENNReal.ofReal_eq_zero.mp hs.symm
  linarith

/-- The Gaussian quantile, the left-continuous inverse of `Phi`. -/
noncomputable def zq (t : ℝ) : ℝ := sInf {x : ℝ | t ≤ Phi x}

theorem set_nonempty {t : ℝ} (ht1 : t < 1) : {x : ℝ | t ≤ Phi x}.Nonempty := by
  have h := (tendsto_order.1 (tendsto_cdf_atTop gam)).1 t ht1
  obtain ⟨x, hx⟩ := h.exists
  exact ⟨x, le_of_lt hx⟩

theorem set_bdd {t : ℝ} (ht0 : 0 < t) : BddBelow {x : ℝ | t ≤ Phi x} := by
  have h := (tendsto_order.1 (tendsto_cdf_atBot gam)).2 t ht0
  obtain ⟨a, ha⟩ := Filter.eventually_atBot.1 h
  refine ⟨a, fun x hx => ?_⟩
  by_contra hlt
  push_neg at hlt
  exact absurd hx (not_le.mpr (ha x hlt.le))

theorem set_closed (t : ℝ) : IsClosed {x : ℝ | t ≤ Phi x} :=
  isClosed_le continuous_const Phi_continuous

/-- **The quantile inverts the distribution function** on `(0, 1)`. -/
theorem Phi_zq {t : ℝ} (ht0 : 0 < t) (ht1 : t < 1) : Phi (zq t) = t := by
  have hmem : t ≤ Phi (zq t) := (set_closed t).csInf_mem (set_nonempty ht1) (set_bdd ht0)
  refine le_antisymm ?_ hmem
  have hlt : ∀ x, x < zq t → Phi x < t := by
    intro x hx
    by_contra h
    push_neg at h
    exact absurd (csInf_le (set_bdd ht0) h) (not_le.mpr hx)
  have htend : Tendsto Phi (𝓝[<] (zq t)) (𝓝 (Phi (zq t))) :=
    (Phi_continuous.continuousAt (x := zq t)).tendsto.mono_left nhdsWithin_le_nhds
  exact le_of_tendsto htend (eventually_nhdsWithin_of_forall (fun x hx => (hlt x hx).le))

/-- **The quantile is monotone** on `(0, 1)`. -/
theorem zq_mono' {s t : ℝ} (hs0 : 0 < s) (hst : s ≤ t) (ht1 : t < 1) : zq s ≤ zq t :=
  csInf_le_csInf (set_bdd hs0) (set_nonempty ht1) (fun _ hx => le_trans hst hx)

theorem Phi_zero : Phi 0 = 1 / 2 := by
  have h := Phi_symm 0
  rw [neg_zero] at h
  linarith

theorem gam_Ioo_pos {a b : ℝ} (hab : a < b) : 0 < gam (Ioo a b) := by
  rw [show gam = volume.withDensity (gaussianPDF 0 1) from
    gaussianReal_of_var_ne_zero 0 one_ne_zero, withDensity_apply _ measurableSet_Ioo,
    lintegral_pos_iff_support (measurable_gaussianPDF 0 1)]
  have hsupp : Function.support (gaussianPDF 0 1) = univ := by
    ext x
    simp [Function.mem_support, (gaussianPDF_pos 0 one_ne_zero x).ne']
  rw [hsupp, Measure.restrict_apply MeasurableSet.univ, univ_inter, Real.volume_Ioo]
  exact ENNReal.ofReal_pos.mpr (by linarith)

theorem Phi_lt_half {x : ℝ} (hx : x < 0) : Phi x < 1 / 2 := by
  have h := StieltjesFunction.measure_Ioc (cdf gam) x 0
  rw [measure_cdf] at h
  have hpos : 0 < gam (Ioc x 0) :=
    lt_of_lt_of_le (gam_Ioo_pos hx) (measure_mono Ioo_subset_Ioc_self)
  rw [h] at hpos
  have h2 := ENNReal.ofReal_pos.mp hpos
  rw [← Phi_zero]
  linarith

/-- **The median of the Gaussian law is zero.** -/
theorem zq_half' : zq (1 / 2) = 0 := by
  apply le_antisymm
  · exact csInf_le (set_bdd (by norm_num)) (show (1 / 2 : ℝ) ≤ Phi 0 by rw [Phi_zero])
  · apply le_csInf (set_nonempty (by norm_num))
    intro x hx
    by_contra h
    push_neg at h
    exact absurd hx (not_le.mpr (Phi_lt_half h))

/-- **The Gaussian law is a model of `SymCdf`.** -/
noncomputable def symCdfGaussian : Certgen.Power.SymCdf Real where
  __ := Certgen.instLinOrdFieldDivReal
  cdf := Phi
  cdf_mono := fun _ _ h => Phi_mono h
  cdf_symm := Phi_symm
  cdf_nonneg := fun x => cdf_nonneg gam x
  cdf_le_one := fun x => cdf_le_one gam x
  zq := zq
  zq_char := fun ht0 ht1 => Phi_zq ht0 ht1
  zq_mono := fun hs0 hst ht1 => zq_mono' hs0 hst ht1
  zq_half := by
    have h : (1 / (1 + 1) : Real) = 1 / 2 := by norm_num
    show zq (1 / (1 + 1)) = 0
    rw [h]
    exact zq_half'

/-- **The MDD power algebra for the Gaussian z-test**: an effect of at least
`z_{1-a/2} + z_b` standard units is detected with probability at least `b`. -/
theorem mdd_power_gaussian (a b g : ℝ) (hb0 : 0 < b) (hb1 : b < 1)
    (hg : zq (1 - a / 2) + zq b ≤ g) :
    b ≤ Phi (g - zq (1 - a / 2)) + Phi (-g - zq (1 - a / 2)) := by
  letI : Certgen.Power.SymCdf Real := symCdfGaussian
  have h2 : (1 - a / ((1 : ℝ) + 1)) = 1 - a / 2 := by norm_num
  have h := Certgen.Power.mdd_power (α := ℝ) (a := a) (b := b) (g := g) hb0 hb1 (by
    show zq (1 - a / ((1 : ℝ) + 1)) + zq b ≤ g
    rw [h2]
    exact hg)
  unfold Certgen.Power.power2 at h
  simpa [h2] using h

end Gaussian

/-! ## Axiom audit -/

/-- info: 'CertgenBridge.Gaussian.symCdfGaussian' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Gaussian.symCdfGaussian

/-- info: 'CertgenBridge.Gaussian.mdd_power_gaussian' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Gaussian.mdd_power_gaussian

/-- info: 'CertgenBridge.Gaussian.Phi_symm' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Gaussian.Phi_symm

/-- info: 'CertgenBridge.Gaussian.Phi_continuous' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Gaussian.Phi_continuous

/-- info: 'CertgenBridge.Gaussian.Phi_zq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Gaussian.Phi_zq

/-- info: 'CertgenBridge.Gaussian.zq_mono'' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Gaussian.zq_mono'

/-- info: 'CertgenBridge.Gaussian.zq_half'' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Gaussian.zq_half'

end CertgenBridge
