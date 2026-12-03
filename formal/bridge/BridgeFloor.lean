import BridgeBracket
import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.MeasureTheory.Integral.Lebesgue
import Mathlib.MeasureTheory.Integral.Bochner
import Mathlib.Topology.Order.Lattice

/-!
# The floor is positive (Proposition 1)

Let `P` be a probability measure without atoms on a normed space `E` with
its Borel σ-algebra and a countable base (every `ℝ^p`), and let `X` and `X'`
be independent samples of size `n ≥ 1` of `P`, that is, distributed as the
product `Pⁿ ⊗ Pⁿ`. Then almost surely no point of `X'` equals the first point
of `X` (`ae_first_ne`), so the plug-in distance is positive almost surely and
the floor `φ_P(n) = E D(X, X')` and the squared floor `φ₂,P(n) = E D²(X, X')`
are positive (`floor_pos`, `sq_floor_pos`). The expectations are Lebesgue
integrals in `[0, ∞]`, so no integrability assumption is needed for the
statement. `W₂(P, P) = 0` is `Bracket.w2sq_self`.

The second part of Proposition 1 is `unbiased_neg`: an integrable
statistic with expectation zero (an unbiased estimator of a discrepancy that
vanishes when both laws are equal, evaluated on equal laws) that is not
almost surely constant is negative with positive probability. Its finite
form, for replicate values summing to zero, is
`Replicates.exists_neg_of_sum_zero` of the core.
-/

open MeasureTheory Filter

namespace CertgenBridge
namespace Floor

open CertgenBridge.Assignment CertgenBridge.Bracket

variable {E : Type*} [NormedAddCommGroup E]

/-- The plug-in distance is positive as soon as one point of the first sample
equals no point of the second. -/
theorem mincost_pos_of_ne {n : ℕ} (hn : 0 < n) {x y : Fin n → E}
    (h : ∀ j, x ⟨0, hn⟩ ≠ y j) : 0 < mincost x y := by
  obtain ⟨σ, hσ⟩ := exists_isOptimal x y
  rw [mincost_eq_of_isOptimal hσ]
  have h0 : 0 < ‖x ⟨0, hn⟩ - y (σ ⟨0, hn⟩)‖ ^ 2 := by
    have : x ⟨0, hn⟩ - y (σ ⟨0, hn⟩) ≠ 0 := sub_ne_zero.mpr (h _)
    positivity
  calc 0 < ‖x ⟨0, hn⟩ - y (σ ⟨0, hn⟩)‖ ^ 2 := h0
    _ ≤ Assignment.cost x y σ :=
      Finset.single_le_sum (f := fun i => ‖x i - y (σ i)‖ ^ 2) (fun _ _ => sq_nonneg _)
        (Finset.mem_univ _)

theorem D2_pos_of_ne {n : ℕ} (hn : 0 < n) {x y : Fin n → E}
    (h : ∀ j, x ⟨0, hn⟩ ≠ y j) : 0 < D2 x y :=
  div_pos (mincost_pos_of_ne hn h) (Nat.cast_pos.mpr hn)

/-- The squared plug-in distance is a continuous function of the two samples. -/
theorem continuous_D2 {n : ℕ} :
    Continuous (fun z : (Fin n → E) × (Fin n → E) => D2 z.1 z.2) := by
  unfold D2 mincost
  apply Continuous.div_const
  apply Continuous.finset_inf'_apply
  intro σ _
  unfold Assignment.cost
  exact continuous_finset_sum _ (fun i _ =>
    (((continuous_apply i).comp continuous_fst).sub
      ((continuous_apply (σ i)).comp continuous_snd)).norm.pow 2)

variable [MeasurableSpace E] [BorelSpace E] [SecondCountableTopology E]

/-- Under an atomless law, almost surely no point of the second sample equals
the first point of the first sample. -/
theorem ae_first_ne {n : ℕ} (hn : 0 < n) (P : Measure E) [IsProbabilityMeasure P]
    [NoAtoms P] :
    ∀ᵐ z ∂((Measure.pi fun _ : Fin n => P).prod (Measure.pi fun _ : Fin n => P)),
      ∀ j, z.1 ⟨0, hn⟩ ≠ z.2 j := by
  have hmeas : MeasurableSet {z : (Fin n → E) × (Fin n → E) | ∀ j, z.1 ⟨0, hn⟩ ≠ z.2 j} := by
    have : {z : (Fin n → E) × (Fin n → E) | ∀ j, z.1 ⟨0, hn⟩ ≠ z.2 j}
        = ⋂ j, {z | z.1 ⟨0, hn⟩ = z.2 j}ᶜ := by
      ext z
      simp
    rw [this]
    refine MeasurableSet.iInter (fun j => (IsClosed.measurableSet ?_).compl)
    exact isClosed_eq ((continuous_apply _).comp continuous_fst)
      ((continuous_apply j).comp continuous_snd)
  rw [Measure.ae_prod_iff_ae_ae hmeas]
  refine Eventually.of_forall (fun x => ?_)
  rw [ae_all_iff]
  intro j
  exact (Measure.ae_eval_ne (μ := fun _ : Fin n => P) j (x ⟨0, hn⟩)).mono
    (fun y hy => Ne.symm hy)

/-- **Proposition 1, the squared floor is positive**:
`φ₂,P(n) = E D²(X, X') > 0` for an atomless `P` and `n ≥ 1`. -/
theorem sq_floor_pos {n : ℕ} (hn : 0 < n) (P : Measure E) [IsProbabilityMeasure P]
    [NoAtoms P] :
    0 < ∫⁻ z, ENNReal.ofReal (D2 z.1 z.2)
      ∂((Measure.pi fun _ : Fin n => P).prod (Measure.pi fun _ : Fin n => P)) := by
  have hf : Measurable (fun z : (Fin n → E) × (Fin n → E) => ENNReal.ofReal (D2 z.1 z.2)) :=
    ENNReal.measurable_ofReal.comp continuous_D2.measurable
  rw [lintegral_pos_iff_support hf, pos_iff_ne_zero]
  intro h0
  have h1 := measure_zero_iff_ae_nmem.mp h0
  obtain ⟨z, hz1, hz2⟩ := ((ae_first_ne hn P).and h1).exists
  apply hz2
  rw [Function.mem_support]
  exact (ENNReal.ofReal_pos.mpr (D2_pos_of_ne hn hz1)).ne'

/-- **Proposition 1, the floor is positive**: `φ_P(n) = E D(X, X') > 0`. -/
theorem floor_pos {n : ℕ} (hn : 0 < n) (P : Measure E) [IsProbabilityMeasure P]
    [NoAtoms P] :
    0 < ∫⁻ z, ENNReal.ofReal √(D2 z.1 z.2)
      ∂((Measure.pi fun _ : Fin n => P).prod (Measure.pi fun _ : Fin n => P)) := by
  have hf : Measurable
      (fun z : (Fin n → E) × (Fin n → E) => ENNReal.ofReal √(D2 z.1 z.2)) :=
    ENNReal.measurable_ofReal.comp (Real.continuous_sqrt.comp continuous_D2).measurable
  rw [lintegral_pos_iff_support hf, pos_iff_ne_zero]
  intro h0
  have h1 := measure_zero_iff_ae_nmem.mp h0
  obtain ⟨z, hz1, hz2⟩ := ((ae_first_ne hn P).and h1).exists
  apply hz2
  rw [Function.mem_support]
  exact (ENNReal.ofReal_pos.mpr (Real.sqrt_pos.mpr (D2_pos_of_ne hn hz1))).ne'

/-- **Proposition 1, second part.** An integrable statistic with expectation
zero that is not almost surely constant is negative with positive
probability. -/
theorem unbiased_neg {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {f : Ω → ℝ} (hf : Integrable f μ) (h0 : ∫ ω, f ω ∂μ = 0)
    (hnc : ¬ ∃ c : ℝ, ∀ᵐ ω ∂μ, f ω = c) :
    0 < μ {ω | f ω < 0} := by
  rw [pos_iff_ne_zero]
  intro hzero
  apply hnc
  refine ⟨0, ?_⟩
  have hnn : 0 ≤ᵐ[μ] f := by
    rw [Filter.EventuallyLE, ae_iff]
    simpa [not_le] using hzero
  filter_upwards [(integral_eq_zero_iff_of_nonneg_ae hnn hf).mp h0] with ω hω
  simpa using hω

end Floor
end CertgenBridge
