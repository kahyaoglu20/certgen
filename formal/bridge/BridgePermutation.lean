import BridgeExpectation
import CertgenFormal.Exchangeable
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Group.Action.Basic
import Mathlib.Algebra.BigOperators.Fin

/-!
# Exchangeability of the Monte Carlo permutation statistics (Proposition 7)

`CertgenFormal/Exchangeable.lean` proves the permutation p-value exact
when the vector of statistics `(T₀, T₁, …, T_B)` is invariant in law under
the exchange of coordinate `0` with any other (`SwapInvariant`), and
leaves that invariance to Hemerik and Goeman (2018, Theorem 2). This file
proves it.

A finite group `G` acts on the data `Z`, whose law is invariant under the
action (for the test of equality of laws: `G` permutes the `2n` pooled rows,
and two independent samples of one law are invariant). The `B` elements
`π₁, …, π_B` are drawn independently and uniformly from `G`, independently
of the data; their joint law with the data is `jointE`. The statistics are
`T₀ = t(Z)` and `T_b = t(π_b · Z)`.

The proof is the one of Hemerik and Goeman. Averaging over a further uniform
element `g` changes nothing, because the law of the data is invariant; and
`(g, π₁, …, π_B) ↦ (g, π₁ g, …, π_B g)` is a bijection of `G^{B+1}`, so the
vector has the law of `(t(ρ₀ · Z), …, t(ρ_B · Z))` with `ρ₀, …, ρ_B`
independent and uniform (`jointE_vec`). That form is symmetric in the
coordinates (`avg_swap`), which gives `SwapInvariant` (`swapInvariant`) and,
with the core, the exactness of the code's p-value for every statistic
(`permutation_test_exact`).
-/

namespace CertgenBridge
namespace Permutation

open Certgen CertgenBridge.Expect

variable {G : Type*} [Group G] [Fintype G]
variable {Z : Type*} [MulAction G Z]
variable {Ω : Type*} [Expectation ℝ Ω]

/-! ## The joint law of the data and of the permutations -/

theorem card_fun_pos (B : ℕ) : (0 : ℝ) < Fintype.card (Fin B → G) := by
  exact_mod_cast Fintype.card_pos

/-- The data on `Ω` together with `B` independent uniform elements of `G`:
`E h = E_ω[|G|^{-B} Σ_π h(ω, π)]`. -/
noncomputable def jointE (B : ℕ) : Expectation ℝ (Ω × (Fin B → G)) where
  E h := Expect.E (fun ω => (∑ π : Fin B → G, h (ω, π)) / (Fintype.card (Fin B → G) : ℝ))
  mono hfg := E_mono (fun ω => div_le_div_of_nonneg_right
    (Finset.sum_le_sum (fun π _ => hfg (ω, π))) (card_fun_pos (G := G) B).le)
  add := by
    intro f g
    rw [← E_add]
    apply E_congr
    intro ω
    rw [Finset.sum_add_distrib, add_div]
  const c := by
    show Expect.E (fun _ : Ω => (∑ _π : Fin B → G, c) / (Fintype.card (Fin B → G) : ℝ)) = c
    rw [E_const, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    have := (card_fun_pos (G := G) B).ne'
    field_simp
  smul c f := by
    rw [← E_mul_left]
    apply E_congr
    intro ω
    rw [← Finset.mul_sum, mul_div_assoc]

/-! ## The vector of statistics -/

/-- The statistics `t(ρ_k · z)` of `B + 1` group elements, as a vector indexed
by the natural numbers (zero beyond `B`). -/
noncomputable def vecR {B : ℕ} (t : Z → ℝ) (z : Z) (ρ : Fin (B + 1) → G) : ℕ → ℝ :=
  fun k => if h : k < B + 1 then t (ρ ⟨k, h⟩ • z) else 0

/-- The Monte Carlo vector: the observed statistic `t(Z)` and the statistics
`t(π_b · Z)` of the `B` drawn elements. -/
noncomputable def Tvec {B : ℕ} (t : Z → ℝ) (D : Ω → Z) (p : Ω × (Fin B → G)) : ℕ → ℝ :=
  vecR t (D p.1) (Fin.cons 1 p.2)

/-- `(g, π) ↦ (g, π₁ g, …, π_B g)`, a bijection of `G × G^B` onto `G^{B+1}`. -/
def shiftEquiv (B : ℕ) : G × (Fin B → G) ≃ (Fin (B + 1) → G) where
  toFun p := Fin.cons p.1 (fun b => p.2 b * p.1)
  invFun ρ := (ρ 0, fun b => ρ b.succ * (ρ 0)⁻¹)
  left_inv p := by
    rcases p with ⟨g, π⟩
    simp
  right_inv ρ := by
    funext k
    refine Fin.cases ?_ (fun b => ?_) k
    · simp
    · simp

omit [Fintype G] in
theorem vecR_shift {B : ℕ} (t : Z → ℝ) (z : Z) (g : G) (π : Fin B → G) :
    vecR t (g • z) (Fin.cons 1 π) = vecR t z (shiftEquiv B (g, π)) := by
  funext k
  unfold vecR
  by_cases hk : k < B + 1
  · rw [dif_pos hk, dif_pos hk]
    show t ((Fin.cons 1 π : Fin (B + 1) → G) ⟨k, hk⟩ • g • z)
      = t ((Fin.cons g (fun b => π b * g) : Fin (B + 1) → G) ⟨k, hk⟩ • z)
    rcases k with _ | k
    · simp
    · have hk' : k < B := by omega
      have e1 : (⟨k + 1, hk⟩ : Fin (B + 1)) = (⟨k, hk'⟩ : Fin B).succ := rfl
      rw [e1, Fin.cons_succ, Fin.cons_succ, mul_smul]
  · rw [dif_neg hk, dif_neg hk]

/-- **Averaging over a further element.** For fixed data, the average over
`g` and `π` of a function of `vecR (g · z) (1, π)` is its average over
`ρ ∈ G^{B+1}` of `vecR z ρ`. -/
theorem sum_shift {B : ℕ} (t : Z → ℝ) (z : Z) (F : (ℕ → ℝ) → ℝ) :
    ∑ g : G, ∑ π : Fin B → G, F (vecR t (g • z) (Fin.cons 1 π))
      = ∑ ρ : Fin (B + 1) → G, F (vecR t z ρ) := by
  rw [← Fintype.sum_prod_type']
  simp only [vecR_shift]
  exact Equiv.sum_comp (shiftEquiv B) (fun ρ => F (vecR t z ρ))

/-- The expectation of every function of the Monte Carlo vector is the
average over `G^{B+1}`: the vector has the law of
`(t(ρ₀ · Z), …, t(ρ_B · Z))` with independent uniform `ρ`. -/
theorem jointE_vec {B : ℕ} (t : Z → ℝ) (D : Ω → Z)
    (hD : ∀ (g : G) (f : Z → ℝ), Expect.E (fun ω => f (g • D ω)) = Expect.E (fun ω => f (D ω)))
    (F : (ℕ → ℝ) → ℝ) :
    (jointE (G := G) B).E (fun p => F (Tvec t D p))
      = Expect.E (fun ω => (∑ ρ : Fin (B + 1) → G, F (vecR t (D ω) ρ))
          / (Fintype.card (Fin (B + 1) → G) : ℝ)) := by
  set cB : ℝ := ((Fintype.card (Fin B → G) : ℕ) : ℝ) with hcB
  set cG : ℝ := ((Fintype.card G : ℕ) : ℝ) with hcG
  have hcG0 : 0 < cG := by rw [hcG]; exact_mod_cast (Fintype.card_pos : 0 < Fintype.card G)
  have hcB0 : 0 < cB := card_fun_pos B
  have hcard : (Fintype.card (Fin (B + 1) → G) : ℝ) = cG * cB := by
    rw [hcG, hcB, Fintype.card_fun, Fintype.card_fun, Fintype.card_fin, Fintype.card_fin,
      pow_succ]
    push_cast
    ring
  -- the joint expectation, written over the data
  have h0 : (jointE (G := G) B).E (fun p => F (Tvec t D p))
      = Expect.E (fun ω => (∑ π : Fin B → G, F (vecR t (D ω) (Fin.cons 1 π))) / cB) := rfl
  -- invariance of the data under every g
  have hinv : ∀ g : G, Expect.E (fun ω => (∑ π : Fin B → G,
      F (vecR t (g • D ω) (Fin.cons 1 π))) / cB)
      = Expect.E (fun ω => (∑ π : Fin B → G, F (vecR t (D ω) (Fin.cons 1 π))) / cB) :=
    fun g => hD g (fun z => (∑ π : Fin B → G, F (vecR t z (Fin.cons 1 π))) / cB)
  rw [h0]
  calc Expect.E (fun ω => (∑ π : Fin B → G, F (vecR t (D ω) (Fin.cons 1 π))) / cB)
      = (1 / cG) * ∑ g : G, Expect.E (fun ω => (∑ π : Fin B → G,
          F (vecR t (g • D ω) (Fin.cons 1 π))) / cB) := by
        simp only [hinv, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
        rw [← hcG]
        field_simp
    _ = Expect.E (fun ω => (1 / cG) * ∑ g : G, (∑ π : Fin B → G,
          F (vecR t (g • D ω) (Fin.cons 1 π))) / cB) := by
        rw [E_mul_left, E_sum]
    _ = Expect.E (fun ω => (∑ ρ : Fin (B + 1) → G, F (vecR t (D ω) ρ))
          / (Fintype.card (Fin (B + 1) → G) : ℝ)) := by
        apply E_congr
        intro ω
        rw [← Finset.sum_div, sum_shift, hcard]
        field_simp

/-! ## Symmetry and exactness -/

/-- The transposition of `0` and `j` in `Fin (B + 1)`. -/
def tr {B j : ℕ} (hj : j < B + 1) : Equiv.Perm (Fin (B + 1)) := Equiv.swap 0 ⟨j, hj⟩

omit [Fintype G] in
theorem vecR_swap0 {B j : ℕ} (hj : j < B + 1) (t : Z → ℝ) (z : Z) (ρ : Fin (B + 1) → G) :
    (fun k => vecR t z ρ (Exch.swap0 j k)) = vecR t z (fun k => ρ (tr hj k)) := by
  funext k
  unfold vecR
  by_cases hk : k < B + 1
  · have hk2 : Exch.swap0 j k < B + 1 := (Exch.swap0_lt hj).mpr hk
    rw [dif_pos hk2, dif_pos hk]
    congr 3
    apply Fin.ext
    simp only [tr, Equiv.swap_apply_def, Exch.swap0]
    by_cases h0 : k = 0
    · subst h0; simp
    · by_cases hkj : k = j
      · subst hkj
        have : (⟨k, hk⟩ : Fin (B + 1)) ≠ 0 := fun h => h0 (congrArg Fin.val h)
        simp [h0, this]
      · have h1 : (⟨k, hk⟩ : Fin (B + 1)) ≠ 0 := fun h => h0 (congrArg Fin.val h)
        have h2 : (⟨k, hk⟩ : Fin (B + 1)) ≠ ⟨j, hj⟩ := fun h => hkj (congrArg Fin.val h)
        simp [h0, hkj, h1, h2]
  · have hs : Exch.swap0 j k = k := by
      unfold Exch.swap0
      have h0 : k ≠ 0 := by omega
      have h1 : k ≠ j := by omega
      simp [h0, h1]
    rw [hs, dif_neg hk, dif_neg hk]

/-- **The average over `G^{B+1}` is symmetric** in the coordinates. -/
theorem avg_swap {B j : ℕ} (hj : j < B + 1) (t : Z → ℝ) (z : Z) (F : (ℕ → ℝ) → ℝ) :
    ∑ ρ : Fin (B + 1) → G, F (fun k => vecR t z ρ (Exch.swap0 j k))
      = ∑ ρ : Fin (B + 1) → G, F (vecR t z ρ) := by
  simp only [vecR_swap0 hj]
  let e : (Fin (B + 1) → G) ≃ (Fin (B + 1) → G) :=
    { toFun := fun ρ k => ρ (tr hj k)
      invFun := fun ρ k => ρ ((tr hj).symm k)
      left_inv := fun ρ => by funext k; simp
      right_inv := fun ρ => by funext k; simp }
  exact Equiv.sum_comp e (fun ρ => F (vecR t z ρ))

/-- **The Monte Carlo vector is exchangeable** in the sense of the core:
its law is invariant under the exchange of coordinate `0` with any
coordinate `j ≤ B`. -/
theorem swapInvariant {B : ℕ} (t : Z → ℝ) (D : Ω → Z)
    (hD : ∀ (g : G) (f : Z → ℝ), Expect.E (fun ω => f (g • D ω)) = Expect.E (fun ω => f (D ω))) :
    @Exch.SwapInvariant ℝ (Ω × (Fin B → G)) _ (jointE (G := G) B) (B + 1) (Tvec t D) := by
  intro j hj F
  show (jointE (G := G) B).E (fun p => F (Tvec t D p))
    = (jointE (G := G) B).E (fun p => (fun v => F (fun k => v (Exch.swap0 j k))) (Tvec t D p))
  rw [jointE_vec t D hD F, jointE_vec t D hD (fun v => F (fun k => v (Exch.swap0 j k)))]
  apply E_congr
  intro ω
  rw [avg_swap hj]

/-- **Proposition 7.** For data whose law is invariant under a finite group
`G` and `B` independent uniform elements of `G`, the code's p-value
`(1 + #{b : t(π_b · Z) ≥ t(Z)}) / (B + 1)` is at most `α` with probability
at most `α`, for every statistic `t` and every `α ∈ [0, 1]`. -/
theorem permutation_test_exact {B : ℕ} (t : Z → ℝ) (D : Ω → Z)
    (hD : ∀ (g : G) (f : Z → ℝ), Expect.E (fun ω => f (g • D ω)) = Expect.E (fun ω => f (D ω)))
    (a : ℝ) (h0 : 0 ≤ a) (h1 : a ≤ 1) :
    @ExpectationOps.prob ℝ (Ω × (Fin B → G)) _ (jointE (G := G) B)
      (fun p => MC.pUpCode ((List.range B).map (fun k => Tvec t D p (k + 1))) (Tvec t D p 0) ≤ a)
      ≤ a :=
  @Exch.permutation_pvalue_valid ℝ (Ω × (Fin B → G)) _ (jointE (G := G) B) B (Tvec t D)
    (swapInvariant t D hD) a h0 h1

/-- The lower-tail p-value of the same test is exact as well. -/
theorem permutation_test_exact_lower {B : ℕ} (t : Z → ℝ) (D : Ω → Z)
    (hD : ∀ (g : G) (f : Z → ℝ), Expect.E (fun ω => f (g • D ω)) = Expect.E (fun ω => f (D ω)))
    (a : ℝ) (h0 : 0 ≤ a) (h1 : a ≤ 1) :
    @ExpectationOps.prob ℝ (Ω × (Fin B → G)) _ (jointE (G := G) B)
      (fun p => MC.pLoCode ((List.range B).map (fun k => Tvec t D p (k + 1))) (Tvec t D p 0) ≤ a)
      ≤ a :=
  @Exch.permutation_pvalue_lower_valid ℝ (Ω × (Fin B → G)) _ (jointE (G := G) B) B (Tvec t D)
    (swapInvariant t D hD) a h0 h1

end Permutation
end CertgenBridge
