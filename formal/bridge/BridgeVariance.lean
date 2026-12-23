import BridgeConcentration
import BridgeUnequal

/-!
# The variance of the plug-in distance at every sample size
(Theorem 1 (i), (ii))

Optimal potentials of the transport problem between two samples give a lower
bound for the optimal cost after one point has moved: the potentials stay
feasible, so replacing `x k` by `s` lowers `D²` by at most
`(u (x k) - u s) / n` (`D2u_update_ge`), whatever the two sizes. With the
Efron–Stein inequality this bounds the variance of the squared plug-in
distance by the spread of the empirical potentials, for every `n` and `m`,
for all laws, atoms and unbounded supports included
(`var_D2u_le_potentials`), and Cantelli's inequality turns the bound into an
upper confidence bound for `W₂(P, Q)` that needs no normal approximation
(`potential_upper_bound_coverage`).

`Potentials hn hm x y u v` states what the proof uses of a pair of
potentials: `u` is feasible at every point of the space against the second
sample, `v` against the first, and their means over the samples add up to the
optimal cost. The `c`-transforms of optimal dual variables have these
properties. Feasibility is not asked for two points that are both off the
samples, where it fails in general; a coupling puts no mass there
(`weak_duality`).

The Efron–Stein inequality enters as a cited hypothesis (`EfronStein`), a
property of the sample `Z` and of an independent copy `Z'`, as McDiarmid's
inequality does in `BridgeConcentration.lean`. Part (iii) of the theorem is
in `BridgeNullRate.lean`.
-/

open Finset

namespace CertgenBridge
namespace Variance

open Certgen CertgenBridge.Expect CertgenBridge.Assignment CertgenBridge.Bracket
open CertgenBridge.Concentration CertgenBridge.Empirical CertgenBridge.Unequal

variable {S : Type*} [NormedAddCommGroup S]

/-- What the proof uses of a pair of optimal potentials between the samples
`x` and `y`, extended to the whole space. -/
structure Potentials {n m : ℕ} (hn : 0 < n) (hm : 0 < m) (x : Fin n → S) (y : Fin m → S)
    (u v : S → ℝ) : Prop where
  left : ∀ s j, u s + v (y j) ≤ ‖s - y j‖ ^ 2
  right : ∀ i t, u (x i) + v t ≤ ‖x i - t‖ ^ 2
  tight : (∑ i, u (x i)) / n + (∑ j, v (y j)) / m = D2u hn hm x y

/-- The potentials of `(x, y)` are potentials of `(y, x)`. -/
theorem Potentials.symm {n m : ℕ} {hn : 0 < n} {hm : 0 < m} {x : Fin n → S} {y : Fin m → S}
    {u v : S → ℝ} (h : Potentials hn hm x y u v) : Potentials hm hn y x v u where
  left s j := by
    rw [add_comm, norm_sub_rev]
    exact h.right j s
  right i t := by
    rw [add_comm, norm_sub_rev]
    exact h.left t i
  tight := by rw [add_comm, D2u_comm]; exact h.tight

/-- **Weak duality.** If `u` and `v` are feasible at every point against the
second sample, no coupling of a law `P` and the empirical law of that sample
costs less than `E_P u` plus the mean of `v` over the sample. -/
theorem weak_duality {m : ℕ} (hm : 0 < m) {P : Law S} {y : Fin m → S} {u v : S → ℝ}
    (h : ∀ s j, u s + v (y j) ≤ ‖s - y j‖ ^ 2) {π : Law (S × S)}
    (hπ : IsCoupling π P (emp hm y)) : P.E u + (∑ j, v (y j)) / m ≤ tcost π := by
  classical
  letI : Expectation ℝ (S × S) := π
  set ind : S → ℝ := fun t => if ∃ j, y j = t then 0 else 1 with hind
  set g : S × S → ℝ := fun z => u z.1 + v z.2 - ‖z.1 - z.2‖ ^ 2 with hg
  have h0 : Expect.E (fun z : S × S => ind z.2 ^ 2) = 0 := by
    have e : Expect.E (fun z : S × S => ind z.2 ^ 2) = (emp hm y).E (fun t => ind t ^ 2) :=
      hπ.2 (fun t => ind t ^ 2)
    rw [e]
    show (∑ j, ind (y j) ^ 2) / (m : ℝ) = 0
    have : ∀ j, ind (y j) ^ 2 = 0 := fun j => by
      simp only [hind]
      rw [if_pos ⟨j, rfl⟩]
      norm_num
    rw [Finset.sum_eq_zero (fun j _ => this j), zero_div]
  have hle : ∀ z, g z ≤ max (g z) 0 * ind z.2 := by
    intro z
    by_cases hz : ∃ j, y j = z.2
    · obtain ⟨j, hj⟩ := hz
      have h1 : ind z.2 = 0 := by simp only [hind]; rw [if_pos ⟨j, hj⟩]
      rw [h1, mul_zero]
      have := h z.1 j
      rw [hj] at this
      simp only [hg]
      linarith
    · have h1 : ind z.2 = 1 := by simp only [hind]; rw [if_neg hz]
      rw [h1, mul_one]
      exact le_max_left _ _
  have hE : Expect.E g ≤ 0 := by
    refine (E_mono hle).trans ((E_mul_le _ _).trans ?_)
    rw [h0, Real.sqrt_zero, mul_zero]
  have hsplit : Expect.E g = P.E u + (∑ j, v (y j)) / m - tcost π := by
    have e1 : Expect.E (fun z : S × S => u z.1) = P.E u := hπ.1 u
    have e2 : Expect.E (fun z : S × S => v z.2) = (∑ j, v (y j)) / m := hπ.2 v
    rw [hg, E_sub, E_add, e1, e2]
    rfl
  rw [hsplit] at hE
  linarith

/-- **One point moves**: `D²` falls by at most the difference of the
potential at the old and at the new point, over the size of the sample. -/
theorem D2u_update_ge {n m : ℕ} {hn : 0 < n} {hm : 0 < m} {x : Fin n → S} {y : Fin m → S}
    {u v : S → ℝ} (h : Potentials hn hm x y u v) (k : Fin n) (s : S) :
    D2u hn hm x y - (u (x k) - u s) / n ≤ D2u hn hm (Function.update x k s) y := by
  refine le_w2sq ⟨_, prodLaw_isCoupling _ _⟩ (fun π hπ => ?_)
  refine le_trans (le_of_eq ?_) (weak_duality hm h.left hπ)
  have h3 : ∑ i, u (Function.update x k s i) = ∑ i, u (x i) + (u s - u (x k)) := by
    have e : ∀ i, u (Function.update x k s i)
        = u (x i) + (if i = k then u s - u (x k) else 0) := by
      intro i
      by_cases hi : i = k
      · subst hi; simp
      · simp [Function.update_of_ne hi, hi]
    rw [Finset.sum_congr rfl (fun i _ => e i), Finset.sum_add_distrib, Finset.sum_ite_eq']
    simp
  have h4 : (emp hn (Function.update x k s)).E u
      = (∑ i, u (Function.update x k s i)) / (n : ℝ) := rfl
  rw [h4, h3, ← h.tight]
  ring

/-- The one-sided change of `D²` when `x k` moves to `s`. -/
theorem D2u_sub_update_le {n m : ℕ} {hn : 0 < n} {hm : 0 < m} {x : Fin n → S} {y : Fin m → S}
    {u v : S → ℝ} (h : Potentials hn hm x y u v) (k : Fin n) (s : S) :
    D2u hn hm x y - D2u hn hm (Function.update x k s) y ≤ (u (x k) - u s) / n := by
  linarith [D2u_update_ge h k s]

/-- The one-sided change of `D²` when `y k` moves to `t`. -/
theorem D2u_sub_update_right_le {n m : ℕ} {hn : 0 < n} {hm : 0 < m} {x : Fin n → S}
    {y : Fin m → S} {u v : S → ℝ} (h : Potentials hn hm x y u v) (k : Fin m) (t : S) :
    D2u hn hm x y - D2u hn hm x (Function.update y k t) ≤ (v (y k) - v t) / m := by
  rw [D2u_comm hn hm x, D2u_comm hn hm x]
  exact D2u_sub_update_le h.symm k t

/-- The squared plug-in distance as a function of the `n + m` pooled points. -/
noncomputable def D2uPair {n m : ℕ} (hn : 0 < n) (hm : 0 < m) (z : Fin n ⊕ Fin m → S) : ℝ :=
  D2u hn hm (z ∘ Sum.inl) (z ∘ Sum.inr)

section Prob

variable {Ω : Type*} [Expectation ℝ Ω]

/-- **The Efron–Stein inequality** (Efron and Stein 1981; Boucheron, Lugosi
and Massart 2013, Theorem 3.1), as a property of the sample `Z` and of the
copy `Z'`: for every function `f`,
`Var f(Z) ≤ Σᵢ E (f(Z) - f(Z with Zᵢ replaced by Z'ᵢ))₊²`. The cited theorem
gives it when the coordinates of `Z` are independent and `Z'` is an
independent copy of `Z`. -/
def EfronStein {ι : Type*} [Fintype ι] [DecidableEq ι] (Z Z' : Ω → ι → S) : Prop :=
  ∀ f : (ι → S) → ℝ, var (fun ω => f (Z ω))
    ≤ ∑ i, Expect.E (fun ω => (max (f (Z ω) - f (Function.update (Z ω) i (Z' ω i))) 0) ^ 2)

/-- The bound of Theorem 1 (i) before the expectation: the squared positive
increments of the potentials from the fresh to the sampled points, over `n²`
and `m²`. -/
noncomputable def potentialSpread {n m : ℕ} (z z' : Fin n ⊕ Fin m → S) (u v : S → ℝ) : ℝ :=
  ∑ i, (max ((u (z (Sum.inl i)) - u (z' (Sum.inl i))) / n) 0) ^ 2
    + ∑ j, (max ((v (z (Sum.inr j)) - v (z' (Sum.inr j))) / m) 0) ^ 2

/-- **Theorem 1 (i)**: for all `n` and `m`, the variance of `D²` is at most
the expected spread of the empirical potentials between sampled and fresh
points. No density or bounded support enters. -/
theorem var_D2u_le_potentials {n m : ℕ} (hn : 0 < n) (hm : 0 < m) (Z Z' : Ω → Fin n ⊕ Fin m → S)
    (hES : EfronStein Z Z') (u v : Ω → S → ℝ)
    (hpot : ∀ ω, Potentials hn hm (Z ω ∘ Sum.inl) (Z ω ∘ Sum.inr) (u ω) (v ω)) :
    var (fun ω => D2uPair hn hm (Z ω))
      ≤ Expect.E (fun ω => potentialSpread (Z ω) (Z' ω) (u ω) (v ω)) := by
  refine (hES (D2uPair hn hm)).trans ?_
  unfold potentialSpread
  rw [Fintype.sum_sum_type, E_add, E_sum, E_sum]
  refine add_le_add (Finset.sum_le_sum fun k _ => ?_) (Finset.sum_le_sum fun k _ => ?_)
  · apply E_mono
    intro ω
    have e1 : Function.update (Z ω) (Sum.inl k) (Z' ω (Sum.inl k)) ∘ Sum.inl
        = Function.update (Z ω ∘ Sum.inl) k (Z' ω (Sum.inl k)) :=
      Function.update_comp_eq_of_injective _ Sum.inl_injective k _
    have e2 : Function.update (Z ω) (Sum.inl k) (Z' ω (Sum.inl k)) ∘ Sum.inr
        = Z ω ∘ Sum.inr :=
      Function.update_comp_eq_of_forall_ne _ _ (fun _ => Sum.inr_ne_inl)
    apply pow_le_pow_left₀ (le_max_right _ _)
    apply max_le_max _ le_rfl
    unfold D2uPair
    rw [e1, e2]
    exact D2u_sub_update_le (hpot ω) k _
  · apply E_mono
    intro ω
    have e1 : Function.update (Z ω) (Sum.inr k) (Z' ω (Sum.inr k)) ∘ Sum.inr
        = Function.update (Z ω ∘ Sum.inr) k (Z' ω (Sum.inr k)) :=
      Function.update_comp_eq_of_injective _ Sum.inr_injective k _
    have e2 : Function.update (Z ω) (Sum.inr k) (Z' ω (Sum.inr k)) ∘ Sum.inl
        = Z ω ∘ Sum.inl :=
      Function.update_comp_eq_of_forall_ne _ _ (fun _ => Sum.inl_ne_inr)
    apply pow_le_pow_left₀ (le_max_right _ _)
    apply max_le_max _ le_rfl
    unfold D2uPair
    rw [e1, e2]
    exact D2u_sub_update_right_le (hpot ω) k _

/-- Cantelli's factor turns any positive bound `V` of a variance into a lower
deviation of probability at most `α`. -/
theorem prb_lower_deviation_le (W : Ω → ℝ) {V α : ℝ} (hV : var W ≤ V) (hV0 : 0 < V)
    (hα0 : 0 < α) (hα1 : α < 1) :
    prb (fun ω => W ω + √((1 - α) / α) * √V ≤ Expect.E W) ≤ α := by
  have hk : 0 < (1 - α) / α := div_pos (by linarith) hα0
  have hs : 0 < √((1 - α) / α) * √V := mul_pos (Real.sqrt_pos.mpr hk) (Real.sqrt_pos.mpr hV0)
  have hc := cantelli (fun ω => -W ω) hs
  have hvar : var (fun ω => -W ω) = var W := by
    unfold var
    apply E_congr
    intro ω
    rw [E_neg]
    ring
  rw [hvar, mul_pow, Real.sq_sqrt hk.le, Real.sq_sqrt hV0.le] at hc
  refine (prb_mono (fun ω hω => ?_)).trans (hc.trans ?_)
  · rw [E_neg]
    linarith
  · have h0 : 0 ≤ var W := var_nonneg W
    rw [div_le_iff₀ (add_pos_of_nonneg_of_pos h0 (mul_pos hk hV0))]
    have h1 : α * ((1 - α) / α * V) = (1 - α) * V := by field_simp
    rw [mul_add, h1]
    nlinarith

/-- **Theorem 1 (ii)**: with `V` the bound of part (i), `D² + k_α V^{1/2}`
with Cantelli's factor `k_α = ((1 - α)/α)^{1/2}` is the square of an upper
confidence bound for `W₂(P, Q)` with coverage at least `1 - α`, for all `n`
and `m`, without a normal approximation. -/
theorem potential_upper_bound_coverage {n m : ℕ} (hn : 0 < n) (hm : 0 < m)
    (Z Z' : Ω → Fin n ⊕ Fin m → S) (hES : EfronStein Z Z') (u v : Ω → S → ℝ)
    (hpot : ∀ ω, Potentials hn hm (Z ω ∘ Sum.inl) (Z ω ∘ Sum.inr) (u ω) (v ω))
    {P Q : Law S} {V α : ℝ}
    (hV : Expect.E (fun ω => potentialSpread (Z ω) (Z' ω) (u ω) (v ω)) ≤ V) (hV0 : 0 < V)
    (hα0 : 0 < α) (hα1 : α < 1)
    (hX : ExpectedEmpirical hn (fun ω => Z ω ∘ Sum.inl) P)
    (hY : ExpectedEmpirical hm (fun ω => Z ω ∘ Sum.inr) Q) :
    prb (fun ω => √(D2uPair hn hm (Z ω) + √((1 - α) / α) * √V) < √(w2sq P Q)) ≤ α := by
  have hup : w2sq P Q ≤ Expect.E (fun ω => D2uPair hn hm (Z ω)) := w2sq_le_E_D2u hn hm hX hY
  refine (prb_mono (fun ω hω => ?_)).trans (prb_lower_deviation_le
    (fun ω => D2uPair hn hm (Z ω))
    ((var_D2u_le_potentials hn hm Z Z' hES u v hpot).trans hV) hV0 hα0 hα1)
  have hW : 0 < √(w2sq P Q) := lt_of_le_of_lt (Real.sqrt_nonneg _) hω
  have hmiss := (Real.sqrt_lt' hW).mp hω
  rw [Real.sq_sqrt (w2sq_nonneg' P Q)] at hmiss
  linarith

end Prob

end Variance
end CertgenBridge
