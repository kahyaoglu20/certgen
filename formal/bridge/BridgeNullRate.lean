import BridgeNullGeometry
import BridgeVariance
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# The order of the null variance (Theorem 1 (iii))

For two samples of one size `n` of a law `P` with a density bounded above and
below on a compact convex set, `Var D² ≤ (C / n) (φ₂(n) + (log n / n)^{2/p})`.

* `side_bound`: on the event `G` that no ball of the scale `l` holds too few
  or too many sample points (`Count`), the mean over the sample of
  `E_t (u(x_i) - u(t))₊²` is at most `C₀ (D² + l²)`, with an explicit `C₀`.
* `null_variance_le`: with Theorem 1 (i), for every `n`,
  `Var D² ≤ (1/n) (2 C₀ (φ₂(n) + l²) + 18 R⁴ P(Gᶜ))`.
* `null_rate`, `null_sd_rate`: with `l = (A log n / n)^{1/p}` and
  `P(Gᶜ) ≤ a / n⁴`, the rate of the theorem and the order of `σ₀`.

Hypotheses, each named in the statements: the Efron–Stein inequality (cited);
independence, as the exchange of expectations (`FreshDraws` and the field
`fubini` of `Regular`); the consequences of the bounds on the density
(`Regular`, `Contracts`), which are volume computations; and the probability
of `G`, which the paper bounds by Chernoff's inequality and a union over a
grid. `Contracts` is asked for the displacement of the empirical potentials
only, not for every function, so that finite probability spaces are models of
all the hypotheses together.
-/

open Finset
open scoped InnerProductSpace

namespace CertgenBridge
namespace NullRate

open Certgen CertgenBridge.Expect CertgenBridge.Assignment CertgenBridge.Bracket
open CertgenBridge.Concentration CertgenBridge.Empirical CertgenBridge.Unequal
open CertgenBridge.Variance

section OneSide

variable {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]
variable {n : ℕ} {K : Set F} {x : Fin n → F} {u v : F → ℝ} {T : F → F} {τ : Fin n → F}
  {P : Law F} {c₁ c₂ c₃ q l r R : ℝ} {b₀ : F}

/-- The constant of the deterministic bound. -/
noncomputable def C₀ (ρ c₃ R : ℝ) : ℝ := ρ * (128 * ρ * R ^ 2 * (1 + c₃) + 4 * R ^ 2)

/-- The function of a neighbour `z` that bounds the increments at a sample
point. -/
noncomputable def nearBound (P : Law F) (u : F → ℝ) (T : F → F) (l : ℝ) (z : F) : ℝ :=
  16 * l ^ 2 * ‖z - T z‖ ^ 2 + (2 * P.E (fun t => max (u z - u t) 0 ^ 2) + 4 * l ^ 4)

omit [InnerProductSpace ℝ F] in
theorem nearBound_nonneg (P : Law F) (u : F → ℝ) (T : F → F) (l : ℝ) (z : F) :
    0 ≤ nearBound P u T l z := by
  have h : 0 ≤ P.E (fun t => max (u z - u t) 0 ^ 2) := law_nonneg P (fun _ => sq_nonneg _)
  unfold nearBound
  positivity

/-- The increments at a sample point and at a neighbour within `l`. -/
theorem increment_near_le (hS : Side K x u v T τ) (hl : 0 < l) (i : Fin n) {z : F}
    (hzx : ‖z - x i‖ ≤ l) :
    P.E (fun t => max (u (x i) - u t) 0 ^ 2) ≤ nearBound P u T l z := by
  have h1 : max (u (x i) - u z) 0 ^ 2 ≤ 8 * l ^ 2 * ‖z - T z‖ ^ 2 + 2 * l ^ 4 := by
    have h2 := potential_sub_le (hS.contT z) (hS.feasT (x i) z)
    rw [norm_sub_rev (x i) z] at h2
    have h3 : max (u (x i) - u z) 0 ≤ 2 * ‖z - T z‖ * l + l ^ 2 := by
      apply max_le _ (by positivity)
      have h4 : 2 * ‖z - T z‖ * ‖z - x i‖ ≤ 2 * ‖z - T z‖ * l :=
        mul_le_mul_of_nonneg_left hzx (by positivity)
      have h5 : ‖z - x i‖ ^ 2 ≤ l ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hzx 2
      linarith
    refine (pow_le_pow_left₀ (le_max_right _ _) h3 2).trans ?_
    nlinarith [sq_nonneg (2 * ‖z - T z‖ * l - l ^ 2)]
  have h6 : P.E (fun t => max (u (x i) - u t) 0 ^ 2)
      ≤ P.E (fun t => 2 * max (u z - u t) 0 ^ 2 + 2 * max (u (x i) - u z) 0 ^ 2) := by
    apply P.mono
    intro t
    have h7 : max (u (x i) - u t) 0 ≤ max (u z - u t) 0 + max (u (x i) - u z) 0 := by
      apply max_le
      · linarith [le_max_left (u z - u t) 0, le_max_left (u (x i) - u z) 0]
      · linarith [le_max_right (u z - u t) 0, le_max_right (u (x i) - u z) 0]
    refine (pow_le_pow_left₀ (le_max_right _ _) h7 2).trans ?_
    nlinarith [sq_nonneg (max (u z - u t) 0 - max (u (x i) - u z) 0)]
  rw [P.add, P.const, law_mul_left] at h6
  unfold nearBound
  linarith

/-- One sample point: averaging over a ball of `K` near it. -/
theorem one_point_le (hS : Side K x u v T τ) (hK : Convex ℝ K) (hD : DiamLE K R)
    (hb : ∀ z, ‖z - b₀‖ ≤ r → z ∈ K) (hR : 0 < R) (hl : 0 < l) (hlR : l ≤ R)
    (hP : Regular P K c₁ c₂ (r / (8 * R)) q l) (i : Fin n) :
    c₁ * q * P.E (fun t => max (u (x i) - u t) 0 ^ 2)
      ≤ P.E (fun z => ind (x i) l z * nearBound P u T l z) := by
  set g := P.E (fun t => max (u (x i) - u t) 0 ^ 2) with hg
  have hg0 : 0 ≤ g := law_nonneg P (fun _ => sq_nonneg _)
  set c := x i + (l / (8 * R)) • (b₀ - x i) with hc
  have hball : ∀ z, ‖z - c‖ ≤ r / (8 * R) * l → z ∈ K ∧ ‖z - x i‖ ≤ l / 8 := fun z hz =>
    ball_near hK hD hb hR hl hlR (hS.memx i) hz
  have hmass := hP.mass_ge c (fun z hz => (hball z hz).1)
  refine (mul_le_mul_of_nonneg_right hmass hg0).trans ?_
  rw [mul_comm, ← law_mul_left]
  apply P.mono
  intro z
  by_cases hz : ‖z - c‖ ≤ r / (8 * R) * l
  · have hzx : ‖z - x i‖ ≤ l := (hball z hz).2.trans (by linarith)
    rw [ind_of_le hz, ind_of_le hzx, mul_one, one_mul]
    exact increment_near_le hS hl i hzx
  · rw [ind_of_not_le hz, mul_zero]
    exact mul_nonneg (ind_nonneg _ _ _) (nearBound_nonneg _ _ _ _ _)

/-- All sample points: every `z` is near at most `c₂ n q` of them. -/
theorem all_points_le (hn : 0 < n) (hS : Side K x u v T τ) (hK : Convex ℝ K) (hD : DiamLE K R)
    (hb : ∀ z, ‖z - b₀‖ ≤ r → z ∈ K) (hR : 0 < R) (hl : 0 < l) (hlR : l ≤ R)
    (hc₁ : 0 < c₁) (hq : 0 < q) (hC : Count K x c₁ c₂ (r / (8 * R)) q l)
    (hP : Regular P K c₁ c₂ (r / (8 * R)) q l) :
    (∑ i, P.E (fun t => max (u (x i) - u t) 0 ^ 2)) / n
      ≤ c₂ / c₁ * P.E (nearBound P u T l) := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hall : c₁ * q * ∑ i, P.E (fun t => max (u (x i) - u t) 0 ^ 2)
      ≤ c₂ * n * q * P.E (nearBound P u T l) := by
    rw [Finset.mul_sum]
    refine (Finset.sum_le_sum (fun i _ => one_point_le hS hK hD hb hR hl hlR hP i)).trans ?_
    rw [← law_sum, ← law_mul_left]
    apply hP.mono
    intro z hz
    rw [← Finset.sum_mul]
    apply mul_le_mul_of_nonneg_right _ (nearBound_nonneg _ _ _ _ _)
    rw [Finset.sum_congr rfl (fun i _ => ind_symm (x i) l z)]
    exact hC.up z hz
  generalize (∑ i, P.E (fun t => max (u (x i) - u t) 0 ^ 2)) = s at hall ⊢
  generalize P.E (nearBound P u T l) = e at hall ⊢
  have h1 : c₁ * s ≤ c₂ * n * e := by
    refine le_of_mul_le_mul_right ?_ hq
    linarith
  rw [div_le_iff₀ hn', div_mul_eq_mul_div, div_mul_eq_mul_div, le_div_iff₀ hc₁]
  linarith

/-- The algebra that collects the constants. -/
theorem collect {A B D l R ρ c₃ : ℝ} (hl : 0 ≤ l) (hlR : l ≤ R) (hρ : 1 ≤ ρ)
    (hc₃ : 0 ≤ c₃) (hD : 0 ≤ D) (hA0 : 0 ≤ A) (hB : B ≤ 8 * R ^ 2 * c₃ * A)
    (hA : A ≤ 8 * l ^ 2 + 8 * ρ * D) :
    ρ * (16 * l ^ 2 * A + (2 * B + 4 * l ^ 4)) ≤ C₀ ρ c₃ R * (D + l ^ 2) := by
  have hl2 : l ^ 2 ≤ R ^ 2 := pow_le_pow_left₀ hl hlR 2
  have h0 : 0 ≤ (ρ - 1) * l ^ 2 := mul_nonneg (by linarith) (sq_nonneg _)
  have hA' : A ≤ 8 * ρ * (D + l ^ 2) := by linarith
  have h1 : l ^ 2 * A ≤ R ^ 2 * A := mul_le_mul_of_nonneg_right hl2 hA0
  have h2 : l ^ 2 * l ^ 2 ≤ R ^ 2 * l ^ 2 := mul_le_mul_of_nonneg_right hl2 (sq_nonneg l)
  have h3 : 16 * R ^ 2 * (1 + c₃) * A ≤ 16 * R ^ 2 * (1 + c₃) * (8 * ρ * (D + l ^ 2)) :=
    mul_le_mul_of_nonneg_left hA' (by positivity)
  have h4 : 0 ≤ 4 * R ^ 2 * D := by positivity
  have h5 : 16 * l ^ 2 * A + (2 * B + 4 * l ^ 4)
      ≤ (128 * ρ * R ^ 2 * (1 + c₃) + 4 * R ^ 2) * (D + l ^ 2) := by
    have e : l ^ 4 = l ^ 2 * l ^ 2 := by ring
    rw [e]
    linarith
  refine (mul_le_mul_of_nonneg_left h5 (by linarith)).trans (le_of_eq ?_)
  unfold C₀
  ring

/-- **The potential at the sample points, on `G`**: the mean over the sample
of `E_t (u(x_i) - u(t))₊²` is at most `C₀ (D² + l²)`. -/
theorem side_bound (hn : 0 < n) (hS : Side K x u v T τ) (hT : Contracts P K T c₃) (hK : Convex ℝ K)
    (hD : DiamLE K R) (hb : ∀ z, ‖z - b₀‖ ≤ r → z ∈ K) (hR : 0 < R) (hl : 0 < l)
    (hlR : l ≤ R) (hc₁ : 0 < c₁) (hc₂ : c₁ ≤ c₂) (hc₃ : 0 ≤ c₃) (hq : 0 < q)
    (hC : Count K x c₁ c₂ (r / (8 * R)) q l) (hP : Regular P K c₁ c₂ (r / (8 * R)) q l) :
    (∑ i, P.E (fun t => max (u (x i) - u t) 0 ^ 2)) / n
      ≤ C₀ (c₂ / c₁) c₃ R * ((∑ i, ‖x i - τ i‖ ^ 2) / n + l ^ 2) := by
  refine (all_points_le hn hS hK hD hb hR hl hlR hc₁ hq hC hP).trans ?_
  have hE : P.E (nearBound P u T l) = 16 * l ^ 2 * P.E (fun s => ‖s - T s‖ ^ 2)
      + (2 * P.E (fun s => P.E (fun t => max (u s - u t) 0 ^ 2)) + 4 * l ^ 4) := by
    unfold nearBound
    rw [P.add, P.add, P.const, law_mul_left, law_mul_left]
  rw [hE]
  exact collect hl.le hlR ((one_le_div hc₁).mpr hc₂) hc₃
    (div_nonneg (Finset.sum_nonneg (fun i _ => sq_nonneg _)) (Nat.cast_nonneg n))
    (law_nonneg P (fun _ => sq_nonneg _)) (E_E_increment_sq_le hS hD hT hP)
    (E_displacement_sq_le hn hS hK hD hb hR hl hlR hc₁ hq hC hP)

/-- **Off `G`** each term is at most `9 R⁴`. -/
theorem side_bound_trivial (hn : 0 < n) (hS : Side K x u v T τ) (hD : DiamLE K R) (hR : 0 < R)
    (hP : ∀ f g : F → ℝ, (∀ s ∈ K, f s ≤ g s) → P.E f ≤ P.E g) :
    (∑ i, P.E (fun t => max (u (x i) - u t) 0 ^ 2)) / n ≤ 9 * R ^ 4 := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  rw [div_le_iff₀ hn']
  have h : ∀ i, P.E (fun t => max (u (x i) - u t) 0 ^ 2) ≤ 9 * R ^ 4 := by
    intro i
    refine (hP _ (fun _ => 9 * R ^ 4) (fun t ht => ?_)).trans (le_of_eq (P.const _))
    have h1 := potential_sub_le (hS.contT t) (hS.feasT (x i) t)
    have h2 : ‖t - T t‖ ≤ R := hD _ ht _ (hS.memT t)
    have h3 : ‖x i - t‖ ≤ R := hD _ (hS.memx i) _ ht
    have h4 : max (u (x i) - u t) 0 ≤ 3 * R ^ 2 := by
      apply max_le _ (by positivity)
      have h5 : ‖t - T t‖ * ‖x i - t‖ ≤ R * R := mul_le_mul h2 h3 (norm_nonneg _) hR.le
      have h6 : ‖x i - t‖ ^ 2 ≤ R ^ 2 := pow_le_pow_left₀ (norm_nonneg _) h3 2
      nlinarith
    calc max (u (x i) - u t) 0 ^ 2 ≤ (3 * R ^ 2) ^ 2 := pow_le_pow_left₀ (le_max_right _ _) h4 2
      _ = 9 * R ^ 4 := by ring
  refine (Finset.sum_le_sum (fun i _ => h i)).trans (le_of_eq ?_)
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

/-! ## Optimal potentials give both sides -/

/-- Optimal potentials of two samples of one size: `Potentials` with attained
minima, `u s = min_j (‖s - y j‖² - v (y j))` attained at `T s`, and
`v t = min_i (‖x i - t‖² - u (x i))` attained at `T' t`. -/
structure OptimalPair (hn : 0 < n) (x y : Fin n → F) (u v : F → ℝ) (T T' : F → F) : Prop where
  pot : Potentials hn hn x y u v
  mem_left : ∀ s, ∃ j, T s = y j
  mem_right : ∀ t, ∃ i, T' t = x i
  attain_left : ∀ s, u s + v (T s) = ‖s - T s‖ ^ 2
  attain_right : ∀ t, v t + u (T' t) = ‖t - T' t‖ ^ 2

omit [InnerProductSpace ℝ F] in
theorem OptimalPair.symm {hn : 0 < n} {y : Fin n → F} {T' : F → F}
    (h : OptimalPair hn x y u v T T') : OptimalPair hn y x v u T' T :=
  ⟨h.pot.symm, h.mem_right, h.mem_left, h.attain_right, h.attain_left⟩

omit [InnerProductSpace ℝ F] in
/-- An optimal assignment is tight for optimal potentials (complementary
slackness), and its squared displacements average to `D²`. -/
theorem OptimalPair.exists_side {hn : 0 < n} {y : Fin n → F} {T' : F → F}
    (h : OptimalPair hn x y u v T T') (hx : ∀ i, x i ∈ K) (hy : ∀ j, y j ∈ K) :
    ∃ τ : Fin n → F, Side K x u v T τ ∧ (∑ i, ‖x i - τ i‖ ^ 2) / n = D2u hn hn x y := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  obtain ⟨σ, hσ⟩ := exists_isOptimal x y
  have hcost : (∑ i, ‖x i - y (σ i)‖ ^ 2) / n = D2u hn hn x y := by
    rw [D2u_eq_D2, D2, mincost_eq_of_isOptimal hσ]
    rfl
  have hsum : ∑ i, (‖x i - y (σ i)‖ ^ 2 - (u (x i) + v (y (σ i)))) = 0 := by
    have h1 := h.pot.tight
    rw [← hcost, ← add_div, div_left_inj' hn'] at h1
    rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, Equiv.sum_comp σ (fun j => v (y j)), h1]
    ring
  have hzero := (Finset.sum_eq_zero_iff_of_nonneg
    (fun i _ => sub_nonneg.mpr (h.pot.left (x i) (σ i)))).mp hsum
  refine ⟨fun i => y (σ i), ⟨hx, fun s => ?_, h.attain_left, fun i => ?_, fun s t => ?_,
    fun s i => h.pot.left _ _⟩, hcost⟩
  · obtain ⟨j, hj⟩ := h.mem_left s
    rw [hj]
    exact hy j
  · linarith [hzero i (Finset.mem_univ i)]
  · obtain ⟨j, hj⟩ := h.mem_left t
    rw [hj]
    exact h.pot.left _ _

end OneSide

/-! ## The bound at every `n` -/

section Random

variable {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]
variable {Ω : Type*} [Expectation ℝ Ω] {n : ℕ} {K : Set F} {P : Law F}
  {c₁ c₂ c₃ q l r R : ℝ} {b₀ : F}

/-- The points of `Z'` are fresh draws from `P`: given the sample, `Z'ᵢ` has
the law `P` (independence, as an iterated expectation). -/
def FreshDraws {ι : Type*} (Z Z' : Ω → ι → F) (P : Law F) : Prop :=
  ∀ i (h : (ι → F) → F → ℝ),
    Expect.E (fun ω => h (Z ω) (Z' ω i)) = Expect.E (fun ω => P.E (h (Z ω)))

theorem max_div_sq (hn : 0 < n) (a : ℝ) :
    (max (a / n) 0) ^ 2 = 1 / (n : ℝ) ^ 2 * max a 0 ^ 2 := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have : max (a / n) 0 = max a 0 / n := by
    rw [← max_div_div_right hn'.le, zero_div]
  rw [this, div_pow]
  ring

omit [InnerProductSpace ℝ F] in
/-- Theorem 1 (i) for two samples of one law, with the fresh points
integrated out. -/
theorem var_le_sides (hn : 0 < n) (Z Z' : Ω → Fin n ⊕ Fin n → F) (hES : EfronStein Z Z')
    (hfresh : FreshDraws Z Z' P) (u v : (Fin n ⊕ Fin n → F) → F → ℝ)
    (T T' : (Fin n ⊕ Fin n → F) → F → F)
    (hpot : ∀ ω, OptimalPair hn (Z ω ∘ Sum.inl) (Z ω ∘ Sum.inr) (u (Z ω)) (v (Z ω))
      (T (Z ω)) (T' (Z ω))) :
    var (fun ω => D2uPair hn hn (Z ω)) ≤ Expect.E (fun ω => 1 / (n : ℝ)
      * ((∑ i, P.E (fun t => max (u (Z ω) (Z ω (Sum.inl i)) - u (Z ω) t) 0 ^ 2)) / n
        + (∑ j, P.E (fun t => max (v (Z ω) (Z ω (Sum.inr j)) - v (Z ω) t) 0 ^ 2)) / n)) := by
  refine (var_D2u_le_potentials hn hn Z Z' hES (fun ω => u (Z ω)) (fun ω => v (Z ω))
    (fun ω => (hpot ω).pot)).trans (le_of_eq ?_)
  have hu : ∀ i : Fin n, Expect.E (fun ω => (max ((u (Z ω) (Z ω (Sum.inl i))
      - u (Z ω) (Z' ω (Sum.inl i))) / n) 0) ^ 2)
      = Expect.E (fun ω => 1 / (n : ℝ) ^ 2
        * P.E (fun t => max (u (Z ω) (Z ω (Sum.inl i)) - u (Z ω) t) 0 ^ 2)) := by
    intro i
    rw [hfresh (Sum.inl i) (fun z t => (max ((u z (z (Sum.inl i)) - u z t) / n) 0) ^ 2)]
    refine E_congr (fun ω => ?_)
    rw [← law_mul_left]
    exact law_congr P (fun t => max_div_sq hn _)
  have hv : ∀ j : Fin n, Expect.E (fun ω => (max ((v (Z ω) (Z ω (Sum.inr j))
      - v (Z ω) (Z' ω (Sum.inr j))) / n) 0) ^ 2)
      = Expect.E (fun ω => 1 / (n : ℝ) ^ 2
        * P.E (fun t => max (v (Z ω) (Z ω (Sum.inr j)) - v (Z ω) t) 0 ^ 2)) := by
    intro j
    rw [hfresh (Sum.inr j) (fun z t => (max ((v z (z (Sum.inr j)) - v z t) / n) 0) ^ 2)]
    refine E_congr (fun ω => ?_)
    rw [← law_mul_left]
    exact law_congr P (fun t => max_div_sq hn _)
  unfold potentialSpread
  rw [E_add, E_sum, E_sum, Finset.sum_congr rfl (fun i _ => hu i),
    Finset.sum_congr rfl (fun j _ => hv j), ← E_sum, ← E_sum, ← E_add]
  refine E_congr (fun ω => ?_)
  rw [← Finset.mul_sum, ← Finset.mul_sum]
  ring

/-- **Theorem 1 (iii) at every `n`.** Let `K` be convex of diameter at most
`R`, containing a ball of radius `r`, let `P` be `Regular` on `K` at the scale
`l ≤ R`, and let `G` be an event on which both samples satisfy `Count`. Then
`Var D²(X, X') ≤ (1/n) (2 C₀ (φ₂(n) + l²) + 18 R⁴ P(Gᶜ))`. -/
theorem null_variance_le (hn : 0 < n) (Z Z' : Ω → Fin n ⊕ Fin n → F) (hES : EfronStein Z Z')
    (hfresh : FreshDraws Z Z' P) (u v : (Fin n ⊕ Fin n → F) → F → ℝ)
    (T T' : (Fin n ⊕ Fin n → F) → F → F)
    (hpot : ∀ ω, OptimalPair hn (Z ω ∘ Sum.inl) (Z ω ∘ Sum.inr) (u (Z ω)) (v (Z ω))
      (T (Z ω)) (T' (Z ω)))
    (hZ : ∀ ω s, Z ω s ∈ K) (hK : Convex ℝ K) (hD : DiamLE K R)
    (hb : ∀ z, ‖z - b₀‖ ≤ r → z ∈ K) (hR : 0 < R) (hl : 0 < l) (hlR : l ≤ R)
    (hc₁ : 0 < c₁) (hc₂ : c₁ ≤ c₂) (hc₃ : 0 ≤ c₃) (hq : 0 < q)
    (hP : Regular P K c₁ c₂ (r / (8 * R)) q l)
    (hT : ∀ ω, Contracts P K (T (Z ω)) c₃ ∧ Contracts P K (T' (Z ω)) c₃) (G : Ω → Prop)
    (hG : ∀ ω, G ω → Count K (Z ω ∘ Sum.inl) c₁ c₂ (r / (8 * R)) q l ∧
      Count K (Z ω ∘ Sum.inr) c₁ c₂ (r / (8 * R)) q l) :
    var (fun ω => D2uPair hn hn (Z ω))
      ≤ 1 / n * (2 * C₀ (c₂ / c₁) c₃ R * (Expect.E (fun ω => D2uPair hn hn (Z ω)) + l ^ 2)
        + 18 * R ^ 4 * prb (fun ω => ¬ G ω)) := by
  classical
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hC0 : 0 ≤ C₀ (c₂ / c₁) c₃ R := by
    have : 0 < c₂ / c₁ := div_pos (lt_of_lt_of_le hc₁ hc₂) hc₁
    unfold C₀
    positivity
  refine (var_le_sides hn Z Z' hES hfresh u v T T' hpot).trans ?_
  rw [E_mul_left]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  have hpt : ∀ ω, (∑ i, P.E (fun t => max (u (Z ω) (Z ω (Sum.inl i)) - u (Z ω) t) 0 ^ 2)) / n
        + (∑ j, P.E (fun t => max (v (Z ω) (Z ω (Sum.inr j)) - v (Z ω) t) 0 ^ 2)) / n
      ≤ 2 * C₀ (c₂ / c₁) c₃ R * (D2uPair hn hn (Z ω) + l ^ 2)
        + 18 * R ^ 4 * (if ¬ G ω then 1 else 0) := by
    intro ω
    obtain ⟨τ, hS, hτ⟩ := (hpot ω).exists_side (K := K) (fun i => hZ ω _) (fun j => hZ ω _)
    obtain ⟨τ', hS', hτ'⟩ :=
      (hpot ω).symm.exists_side (K := K) (fun i => hZ ω _) (fun j => hZ ω _)
    have hD0 : 0 ≤ D2uPair hn hn (Z ω) := D2u_nonneg hn hn _ _
    by_cases hω : G ω
    · have h1 := side_bound hn hS (hT ω).1 hK hD hb hR hl hlR hc₁ hc₂ hc₃ hq (hG ω hω).1 hP
      have h2 := side_bound hn hS' (hT ω).2 hK hD hb hR hl hlR hc₁ hc₂ hc₃ hq (hG ω hω).2 hP
      rw [hτ] at h1
      rw [hτ', D2u_comm] at h2
      rw [if_neg (not_not.mpr hω), mul_zero, add_zero]
      refine (add_le_add h1 h2).trans (le_of_eq ?_)
      unfold D2uPair
      ring
    · have h1 := side_bound_trivial hn hS hD hR hP.mono
      have h2 := side_bound_trivial hn hS' hD hR hP.mono
      rw [if_pos hω]
      refine (add_le_add h1 h2).trans ?_
      have h3 : 0 ≤ 2 * C₀ (c₂ / c₁) c₃ R * (D2uPair hn hn (Z ω) + l ^ 2) := by positivity
      linarith
  refine (E_mono hpt).trans (le_of_eq ?_)
  rw [E_add, E_mul_left, E_add, E_const, E_mul_left]
  unfold prb
  congr 2
  refine E_congr (fun ω => ?_)
  by_cases hω : G ω <;> simp [hω]

/-- The bound without any condition on the scale: `Var D² ≤ 18 R⁴ / n`. -/
theorem null_variance_le_trivial (hn : 0 < n) (Z Z' : Ω → Fin n ⊕ Fin n → F)
    (hES : EfronStein Z Z') (hfresh : FreshDraws Z Z' P) (u v : (Fin n ⊕ Fin n → F) → F → ℝ)
    (T T' : (Fin n ⊕ Fin n → F) → F → F)
    (hpot : ∀ ω, OptimalPair hn (Z ω ∘ Sum.inl) (Z ω ∘ Sum.inr) (u (Z ω)) (v (Z ω))
      (T (Z ω)) (T' (Z ω)))
    (hZ : ∀ ω s, Z ω s ∈ K) (hD : DiamLE K R) (hR : 0 < R)
    (hP : ∀ f g : F → ℝ, (∀ s ∈ K, f s ≤ g s) → P.E f ≤ P.E g) :
    var (fun ω => D2uPair hn hn (Z ω)) ≤ 18 * R ^ 4 / n := by
  refine (var_le_sides hn Z Z' hES hfresh u v T T' hpot).trans ?_
  refine (E_mono (g := fun _ => 18 * R ^ 4 / (n : ℝ)) (fun ω => ?_)).trans
    (le_of_eq (E_const _))
  obtain ⟨τ, hS, -⟩ := (hpot ω).exists_side (K := K) (fun i => hZ ω _) (fun j => hZ ω _)
  obtain ⟨τ', hS', -⟩ :=
    (hpot ω).symm.exists_side (K := K) (fun i => hZ ω _) (fun j => hZ ω _)
  have h1 := side_bound_trivial hn hS hD hR hP
  have h2 := side_bound_trivial hn hS' hD hR hP
  have h3 := mul_le_mul_of_nonneg_left (add_le_add h1 h2)
    (show 0 ≤ 1 / (n : ℝ) by positivity)
  refine h3.trans (le_of_eq ?_)
  ring

end Random

/-! ## The rate -/

section Rate

/-- `(log n / n)^{2/p}` dominates `n⁻⁴` for `p ≥ 1`. -/
theorem inv_pow_four_le {p : ℝ} (hp : 1 ≤ p) {n : ℕ} (hn : 2 ≤ n) :
    1 / (n : ℝ) ^ 4 ≤ (Real.log 2 ^ 2)⁻¹ * (Real.log n / n) ^ (2 / p) := by
  have h2 : (2 : ℝ) ≤ n := by exact_mod_cast hn
  have hn0 : (0 : ℝ) < n := by linarith
  have hl2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hlog : Real.log 2 ≤ Real.log n := Real.log_le_log (by norm_num) h2
  have hL0 : 0 < Real.log n / n := div_pos (by linarith) hn0
  have hL1 : Real.log n / n ≤ 1 := by
    rw [div_le_one hn0]
    linarith [Real.log_le_sub_one_of_pos hn0]
  have h3 : (Real.log n / n) ^ (2 : ℝ) ≤ (Real.log n / n) ^ (2 / p) :=
    Real.rpow_le_rpow_of_exponent_ge hL0 hL1 (div_le_self (by norm_num) hp)
  rw [Real.rpow_two] at h3
  have h4 : Real.log 2 ^ 2 / (n : ℝ) ^ 4 ≤ (Real.log n / n) ^ 2 := by
    rw [div_pow]
    have h5 : Real.log 2 ^ 2 ≤ Real.log n ^ 2 := pow_le_pow_left₀ hl2.le hlog 2
    have h6 : (n : ℝ) ^ 2 ≤ (n : ℝ) ^ 4 := pow_le_pow_right₀ (by linarith) (by norm_num)
    exact div_le_div₀ (sq_nonneg _) h5 (by positivity) h6
  rw [inv_mul_eq_div, le_div_iff₀ (by positivity)]
  calc 1 / (n : ℝ) ^ 4 * Real.log 2 ^ 2 = Real.log 2 ^ 2 / (n : ℝ) ^ 4 := by ring
    _ ≤ _ := h4.trans h3

/-- **Theorem 1 (iii), the rate.** Let `s n = Var D²` and `φ n = φ₂(n)`. If at
the scale `l = (A log n / n)^{1/p}` the bound of `null_variance_le` holds
whenever `l ≤ R`, with `P(Gᶜ) = g n ≤ a / n⁴`, and `s n ≤ M / n` always
(`null_variance_le_trivial`), then
`s n ≤ (C'/n) (φ n + (log n / n)^{2/p})` for all `n ≥ 2`, with one `C'`. -/
theorem null_rate {s φ g : ℕ → ℝ} {p A R C M a : ℝ} (hp : 1 ≤ p) (hA : 0 < A) (hR : 0 < R)
    (hC : 0 ≤ C) (hM : 0 ≤ M) (ha : 0 ≤ a) (hφ : ∀ n, 0 ≤ φ n)
    (hgood : ∀ n : ℕ, 2 ≤ n → (A * (Real.log n / n)) ^ (1 / p) ≤ R →
      s n ≤ 1 / n * (C * (φ n + ((A * (Real.log n / n)) ^ (1 / p)) ^ 2) + M * g n))
    (hg : ∀ n : ℕ, 2 ≤ n → (A * (Real.log n / n)) ^ (1 / p) ≤ R → g n ≤ a / (n : ℝ) ^ 4)
    (htriv : ∀ n : ℕ, 2 ≤ n → s n ≤ M / n) :
    ∃ C' : ℝ, 0 ≤ C' ∧ ∀ n : ℕ, 2 ≤ n →
      s n ≤ C' / n * (φ n + (Real.log n / n) ^ (2 / p)) := by
  have hp0 : 0 < p := by linarith
  set B := A ^ (2 / p) with hB
  have hB0 : 0 < B := Real.rpow_pos_of_pos hA _
  set k := (Real.log 2 ^ 2)⁻¹ with hk
  have hk0 : 0 ≤ k := by positivity
  refine ⟨C + C * B + M * a * k + M * B / R ^ 2, by positivity, fun n hn => ?_⟩
  have h2 : (2 : ℝ) ≤ n := by exact_mod_cast hn
  have hn0 : (0 : ℝ) < n := by linarith
  have hL0 : 0 < Real.log n / n := div_pos (Real.log_pos (by linarith)) hn0
  set L := (Real.log n / n) ^ (2 / p) with hL
  have hL' : 0 < L := Real.rpow_pos_of_pos hL0 _
  have hsq : ((A * (Real.log n / n)) ^ (1 / p)) ^ 2 = B * L := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (by positivity), Real.mul_rpow hA.le hL0.le,
      show 1 / p * ((2 : ℕ) : ℝ) = 2 / p by push_cast; ring]
  have hφn := hφ n
  have hrest : 0 ≤ C * B + M * a * k + M * B / R ^ 2 := by positivity
  rcases le_or_lt ((A * (Real.log n / n)) ^ (1 / p)) R with h | h
  · refine (hgood n hn h).trans ?_
    rw [div_mul_eq_mul_div, one_mul, div_mul_eq_mul_div]
    refine div_le_div_of_nonneg_right ?_ hn0.le
    rw [hsq]
    have h4 : M * g n ≤ M * a * k * L := by
      have h5 : g n ≤ a * (k * L) := by
        refine (hg n hn h).trans ?_
        rw [div_eq_mul_one_div]
        exact mul_le_mul_of_nonneg_left (inv_pow_four_le hp hn) ha
      calc M * g n ≤ M * (a * (k * L)) := mul_le_mul_of_nonneg_left h5 hM
        _ = _ := by ring
    have h6 : 0 ≤ (C * B + M * a * k + M * B / R ^ 2) * φ n := mul_nonneg hrest hφn
    have h7 : 0 ≤ (C + M * B / R ^ 2) * L := by positivity
    linarith
  · refine (htriv n hn).trans ?_
    rw [div_mul_eq_mul_div]
    refine div_le_div_of_nonneg_right ?_ hn0.le
    have h4 : R ^ 2 ≤ B * L := by
      rw [← hsq]
      exact pow_le_pow_left₀ hR.le h.le 2
    have h5 : M ≤ M * B / R ^ 2 * L := by
      rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity), mul_assoc]
      exact mul_le_mul_of_nonneg_left h4 hM
    have h6 : 0 ≤ (C + C * B + M * a * k + M * B / R ^ 2) * φ n := by positivity
    have h7 : 0 ≤ (C + C * B + M * a * k) * L := by positivity
    linarith

/-- **Theorem 1 (iii), the order of `σ₀`**: if moreover
`φ₂(n) ≤ c n^{-2/p}`, then `σ₀(n) ≤ C'' n^{-1/2} (log n / n)^{1/p}`, which is
`O(n^{-1/2-1/p} (log n)^{1/p})`. -/
theorem null_sd_rate {s φ : ℕ → ℝ} {p C' c : ℝ} (hp : 1 ≤ p) (hC : 0 ≤ C') (hc : 0 ≤ c)
    (hs : ∀ n : ℕ, 2 ≤ n → s n ≤ C' / n * (φ n + (Real.log n / n) ^ (2 / p)))
    (hφ : ∀ n : ℕ, 2 ≤ n → φ n ≤ c * (1 / (n : ℝ)) ^ (2 / p)) :
    ∃ C'' : ℝ, 0 ≤ C'' ∧ ∀ n : ℕ, 2 ≤ n →
      √(s n) ≤ C'' * (√(1 / (n : ℝ)) * (Real.log n / n) ^ (1 / p)) := by
  have hl2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  set k := ((Real.log 2)⁻¹) ^ (2 / p) with hk
  have hk0 : 0 ≤ k := by positivity
  refine ⟨√(C' * (c * k + 1)), Real.sqrt_nonneg _, fun n hn => ?_⟩
  have h2 : (2 : ℝ) ≤ n := by exact_mod_cast hn
  have hn0 : (0 : ℝ) < n := by linarith
  have hlog : Real.log 2 ≤ Real.log n := Real.log_le_log (by norm_num) h2
  have hL0 : 0 < Real.log n / n := div_pos (by linarith) hn0
  have h1 : (1 / (n : ℝ)) ^ (2 / p) ≤ k * (Real.log n / n) ^ (2 / p) := by
    rw [hk, ← Real.mul_rpow (by positivity) hL0.le]
    refine Real.rpow_le_rpow (by positivity) ?_ (by positivity)
    rw [inv_mul_eq_div, div_div, div_le_div_iff₀ hn0 (by positivity)]
    nlinarith
  have hsq : (Real.log n / n) ^ (2 / p) = ((Real.log n / n) ^ (1 / p)) ^ 2 := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hL0.le]
    congr 1
    push_cast
    ring
  have hle : s n ≤ C' * (c * k + 1) * (1 / n * ((Real.log n / n) ^ (1 / p)) ^ 2) := by
    refine (hs n hn).trans ?_
    rw [← hsq]
    have h3 : φ n + (Real.log n / n) ^ (2 / p) ≤ (c * k + 1) * (Real.log n / n) ^ (2 / p) := by
      have := (hφ n hn).trans (mul_le_mul_of_nonneg_left h1 hc)
      linarith
    refine (mul_le_mul_of_nonneg_left h3 (by positivity)).trans (le_of_eq ?_)
    ring
  refine (Real.sqrt_le_sqrt hle).trans (le_of_eq ?_)
  rw [Real.sqrt_mul (show 0 ≤ C' * (c * k + 1) by positivity),
    Real.sqrt_mul (show (0 : ℝ) ≤ 1 / (n : ℝ) by positivity), Real.sqrt_sq (by positivity)]

end Rate

end NullRate
end CertgenBridge
