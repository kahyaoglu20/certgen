import Bridge
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-!
# Inequalities for the expectation interface over the reals

The core development (`CertgenFormal/Probability.lean`) states expectations
as a functional with four laws: monotonicity, additivity, constants and
scalar homogeneity. `Bridge.lean` shows that finite probability spaces are
models, and every proof below uses the four laws on explicitly named
functions only, so each result also holds for the Lebesgue integral of a
probability measure whenever those functions are integrable.

This file proves, from the four laws alone, the inequalities that the
statements of the paper need:

* linearity over finite sums (`E_sum`);
* the **Cauchy–Schwarz** inequality `E[fg] ≤ (E f²)^{1/2} (E g²)^{1/2}`
  (`E_mul_le`) and **Minkowski's** inequality in `L²` (`sqrt_E_add_sq_le`);
* the second moment of a sum of pairwise orthogonal terms
  (`E_sq_sum_orth`), behind `Var L = 2 v'Σv / n` (Proposition 4) and the
  variance of the linear part in Proposition 10;
* **Cantelli's** inequality (`cantelli`), behind the level and the power of
  the test of Proposition 8.

The statements of the paper that use these lemmas are indexed, and their
axioms pinned, in `BridgePaper.lean`.
-/

namespace CertgenBridge
namespace Expect

open Certgen

variable {Ω : Type*} [Expectation ℝ Ω]

/-! ## The four laws, in the numerals of Mathlib -/

/-- The expectation of `f`. -/
noncomputable abbrev E (f : Ω → ℝ) : ℝ := Expectation.E f

theorem E_add (f g : Ω → ℝ) : E (fun ω => f ω + g ω) = E f + E g := Expectation.add

theorem E_const (c : ℝ) : E (fun _ : Ω => c) = c := Expectation.const c

theorem E_mul_left (c : ℝ) (f : Ω → ℝ) : E (fun ω => c * f ω) = c * E f :=
  Expectation.smul c f

theorem E_mono {f g : Ω → ℝ} (h : ∀ ω, f ω ≤ g ω) : E f ≤ E g := Expectation.mono h

theorem E_congr {f g : Ω → ℝ} (h : ∀ ω, f ω = g ω) : E f = E g :=
  congrArg _ (funext h)

theorem E_zero : E (fun _ : Ω => (0 : ℝ)) = 0 := E_const 0

theorem E_mul_right (c : ℝ) (f : Ω → ℝ) : E (fun ω => f ω * c) = E f * c := by
  rw [E_congr (g := fun ω => c * f ω) (fun ω => mul_comm _ _), E_mul_left, mul_comm]

theorem E_neg (f : Ω → ℝ) : E (fun ω => -f ω) = -E f := by
  rw [E_congr (g := fun ω => (-1) * f ω) (fun ω => by ring), E_mul_left]
  ring

theorem E_sub (f g : Ω → ℝ) : E (fun ω => f ω - g ω) = E f - E g := by
  rw [E_congr (g := fun ω => f ω + -g ω) (fun ω => by ring), E_add, E_neg]
  ring

theorem E_nonneg {f : Ω → ℝ} (h : ∀ ω, 0 ≤ f ω) : 0 ≤ E f := by
  have := E_mono (f := fun _ => (0 : ℝ)) (g := f) h
  rwa [E_zero] at this

/-- Expectations commute with finite sums. -/
theorem E_sum {ι : Type*} (s : Finset ι) (f : ι → Ω → ℝ) :
    E (fun ω => ∑ i ∈ s, f i ω) = ∑ i ∈ s, E (f i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp only [Finset.sum_empty]; exact E_zero
  | insert ha ih =>
      rw [Finset.sum_insert ha, E_congr (fun ω => Finset.sum_insert ha), E_add, ih]

/-! ## Cauchy–Schwarz and Minkowski -/

/-- A real quadratic that is non-negative everywhere has a non-positive
discriminant, in the form used below. -/
theorem le_sqrt_mul_of_quadratic {A B C : ℝ} (hA : 0 ≤ A)
    (h : ∀ t : ℝ, 0 ≤ t ^ 2 * A - 2 * t * C + B) : C ≤ √A * √B := by
  rcases le_or_lt C 0 with hC | hC
  · exact le_trans hC (mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
  rcases eq_or_lt_of_le hA with hA0 | hApos
  · exfalso
    have := h ((B + 1) / (2 * C))
    rw [← hA0] at this
    field_simp at this
    rw [div_nonneg_iff] at this
    rcases this with ⟨h1, _⟩ | ⟨_, h2⟩
    · nlinarith
    · nlinarith
  · have h1 := h (C / A)
    have hq : C ^ 2 ≤ A * B := by
      have e : (C / A) ^ 2 * A - 2 * (C / A) * C + B = B - C ^ 2 / A := by
        field_simp
        ring
      rw [e] at h1
      have : C ^ 2 / A ≤ B := by linarith
      rw [div_le_iff₀ hApos] at this
      linarith
    calc C = √(C ^ 2) := (Real.sqrt_sq hC.le).symm
      _ ≤ √(A * B) := Real.sqrt_le_sqrt hq
      _ = √A * √B := Real.sqrt_mul hA B

/-- **Cauchy–Schwarz** for the expectation interface. -/
theorem E_mul_le (f g : Ω → ℝ) :
    E (fun ω => f ω * g ω) ≤ √(E (fun ω => f ω ^ 2)) * √(E (fun ω => g ω ^ 2)) := by
  apply le_sqrt_mul_of_quadratic (E_nonneg (fun ω => sq_nonneg _))
  intro t
  have hpt : ∀ ω, (t * f ω - g ω) ^ 2
      = t ^ 2 * f ω ^ 2 + (-(2 * t) * (f ω * g ω) + g ω ^ 2) := fun ω => by ring
  have h0 := E_nonneg (Ω := Ω) (f := fun ω => (t * f ω - g ω) ^ 2) (fun ω => sq_nonneg _)
  rw [E_congr hpt, E_add, E_add, E_mul_left, E_mul_left] at h0
  linarith

/-- **Minkowski's inequality** in `L²` of the expectation interface. -/
theorem sqrt_E_add_sq_le (f g : Ω → ℝ) :
    √(E (fun ω => (f ω + g ω) ^ 2)) ≤ √(E (fun ω => f ω ^ 2)) + √(E (fun ω => g ω ^ 2)) := by
  have hA := E_nonneg (Ω := Ω) (f := fun ω => f ω ^ 2) (fun ω => sq_nonneg _)
  have hB := E_nonneg (Ω := Ω) (f := fun ω => g ω ^ 2) (fun ω => sq_nonneg _)
  have hpt : ∀ ω, (f ω + g ω) ^ 2 = f ω ^ 2 + (2 * (f ω * g ω) + g ω ^ 2) :=
    fun ω => by ring
  have hC := E_mul_le (Ω := Ω) f g
  rw [E_congr hpt, E_add, E_add, E_mul_left]
  rw [Real.sqrt_le_left (by positivity)]
  have e1 := Real.sq_sqrt hA
  have e2 := Real.sq_sqrt hB
  nlinarith

/-! ## Sums of orthogonal terms -/

/-- **Second moment of a sum of orthogonal terms**: if `E[zᵢ zⱼ] = 0` for
`i ≠ j`, then `E (Σᵢ zᵢ)² = Σᵢ E zᵢ²`. -/
theorem E_sq_sum_orth {ι : Type*} [Fintype ι] [DecidableEq ι] (z : ι → Ω → ℝ)
    (horth : ∀ i j, i ≠ j → E (fun ω => z i ω * z j ω) = 0) :
    E (fun ω => (∑ i, z i ω) ^ 2) = ∑ i, E (fun ω => z i ω ^ 2) := by
  have hpt : ∀ ω, (∑ i, z i ω) ^ 2 = ∑ i, ∑ j, z i ω * z j ω := by
    intro ω
    rw [sq, Finset.sum_mul_sum]
  rw [E_congr hpt, E_sum]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [E_sum, Finset.sum_eq_single i]
  · exact E_congr (fun ω => (sq (z i ω)).symm)
  · intro j _ hji
    exact horth i j (Ne.symm hji)
  · intro h
    exact absurd (Finset.mem_univ i) h

/-! ## Probabilities and Cantelli's inequality -/

open Classical in
/-- The probability of an event: the expectation of its indicator. It is the
`prob` of the core (`ExpectationOps.prob`), written with Mathlib's numerals. -/
noncomputable def prb (A : Ω → Prop) : ℝ := E (fun ω => if A ω then 1 else 0)

theorem prb_eq_prob (A : Ω → Prop) : prb A = ExpectationOps.prob (α := ℝ) A := rfl

theorem prb_mono {A B : Ω → Prop} (h : ∀ ω, A ω → B ω) : prb A ≤ prb B := by
  classical
  apply E_mono
  intro ω
  by_cases hA : A ω
  · rw [if_pos hA, if_pos (h ω hA)]
  · rw [if_neg hA]
    split_ifs <;> norm_num

/-- Subadditivity: if every outcome of `A` is an outcome of `B` or of `C`,
then `P(A) ≤ P(B) + P(C)`. -/
theorem prb_le_add {A B C : Ω → Prop} (h : ∀ ω, A ω → B ω ∨ C ω) :
    prb A ≤ prb B + prb C := by
  classical
  unfold prb
  rw [← E_add]
  apply E_mono
  intro ω
  by_cases hA : A ω
  · rw [if_pos hA]
    rcases h ω hA with hB | hC
    · rw [if_pos hB]
      split_ifs <;> norm_num
    · rw [if_pos hC]
      split_ifs <;> norm_num
  · rw [if_neg hA]
    split_ifs <;> norm_num

/-- Markov's step: an event on which a non-negative `g` is at least one has
probability at most `E g`. -/
theorem prb_le_E {A : Ω → Prop} {g : Ω → ℝ} (hg0 : ∀ ω, 0 ≤ g ω)
    (hg1 : ∀ ω, A ω → 1 ≤ g ω) : prb A ≤ E g := by
  classical
  apply E_mono
  intro ω
  by_cases hA : A ω
  · rw [if_pos hA]; exact hg1 ω hA
  · rw [if_neg hA]; exact hg0 ω

/-- The variance `E (W - E W)²`. -/
noncomputable def var (W : Ω → ℝ) : ℝ := E (fun ω => (W ω - E W) ^ 2)

theorem var_nonneg (W : Ω → ℝ) : 0 ≤ var W := E_nonneg (fun _ => sq_nonneg _)

theorem E_sub_mean (W : Ω → ℝ) : E (fun ω => W ω - E W) = 0 := by
  rw [E_sub, E_const, sub_self]

/-- **Cantelli's inequality**: for `s > 0`,
`P(W - E W ≥ s) ≤ Var W / (Var W + s²)`. -/
theorem cantelli (W : Ω → ℝ) {s : ℝ} (hs : 0 < s) :
    prb (fun ω => s ≤ W ω - E W) ≤ var W / (var W + s ^ 2) := by
  set V := var W with hV
  have hV0 : 0 ≤ V := var_nonneg W
  set a := V / s with ha
  have ha0 : 0 ≤ a := div_nonneg hV0 hs.le
  have hsa : 0 < s + a := by linarith
  -- the pointwise bound of the indicator by a quadratic
  have h1 : prb (fun ω => s ≤ W ω - E W)
      ≤ E (fun ω => (W ω - E W + a) ^ 2 / (s + a) ^ 2) := by
    apply prb_le_E
    · intro ω; positivity
    · intro ω hω
      rw [le_div_iff₀ (by positivity), one_mul]
      have : s + a ≤ W ω - E W + a := by linarith
      nlinarith
  -- its expectation
  have h2 : E (fun ω => (W ω - E W + a) ^ 2 / (s + a) ^ 2) = (V + a ^ 2) / (s + a) ^ 2 := by
    have hpt : ∀ ω, (W ω - E W + a) ^ 2 / (s + a) ^ 2
        = (1 / (s + a) ^ 2) * ((W ω - E W) ^ 2 + (2 * a * (W ω - E W) + a ^ 2)) :=
      fun ω => by field_simp; ring
    rw [E_congr hpt, E_mul_left, E_add, E_add, E_mul_left, E_sub_mean, E_const]
    rw [hV, var]
    field_simp
  rw [h2] at h1
  have h3 : (V + a ^ 2) / (s + a) ^ 2 = V / (V + s ^ 2) := by
    have hs0 : s ≠ 0 := hs.ne'
    have hden : V + s ^ 2 ≠ 0 := by positivity
    rw [ha]
    field_simp
    ring
  rw [h3] at h1
  exact h1

end Expect
end CertgenBridge
