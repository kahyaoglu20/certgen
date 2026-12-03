import BridgeBracket
import BridgeKantorovich

/-!
# The plug-in distance is the Wasserstein distance of the empirical measures

The paper defines (§3.1)
`D²(X, Y) = W₂²(μ_n, ν_n) = min_σ (1/n) Σᵢ ‖xᵢ - y_σ(i)‖²`, the second
equality by the Birkhoff–von Neumann argument of §3.8. The bridge takes the
assignment value `Bracket.D2` as its definition; this file proves that it
equals the infimum of the transport cost over **all** couplings of the two
empirical laws (`w2sq_emp_eq_D2`), where a coupling is any law on `S × S`
with the given marginals in the sense of the expectation interface.

* **Upper bound** (`w2sq_emp_le_cost`): every bijection `σ` carries a
  coupling of the two empirical laws whose cost is `(1/n) Σᵢ ‖xᵢ - y_σ(i)‖²`.
* **Lower bound** (`D2_le_tcost`): a coupling `π` of the two empirical laws
  defines the matrix `Mᵢⱼ = E_π[wᵢ(u) w'ⱼ(w)]`, where the weights split the
  mass of a repeated point evenly among its indices. Its rows and columns sum
  to `1/n`, because `π` puts no mass off the two samples, so `n M` is doubly
  stochastic; the cost of `π` is at least the cost of the plan `M`, and by
  Birkhoff's theorem (`Kantorovich.integral_optimum`) at least the cost of a
  permutation. Repeated points are allowed.

With the identity, Lemma 2 and Proposition 13 are stated as in the paper:
the pushforward of a coupling through a map is a coupling of the image laws
(`pushforward_coupling`, `pushforward_bound`), and any bijection of the latent
points bounds the `W₂²` of the decoded empirical laws (`ppc_decoded`,
`ppc_direct`). Optimality of the latent assignment is not needed for the
bounds; it makes them tight.
-/

open Finset Matrix

namespace CertgenBridge
namespace Empirical

open Certgen CertgenBridge.Expect CertgenBridge.Assignment CertgenBridge.Bracket

/-! ## Linearity of a law -/

section LawOps

variable {T : Type*}

theorem law_sub (π : Law T) (f g : T → ℝ) :
    π.E (fun z => f z - g z) = π.E f - π.E g := by
  letI : Expectation ℝ T := π
  exact E_sub f g

theorem law_mul_left (π : Law T) (c : ℝ) (f : T → ℝ) :
    π.E (fun z => c * f z) = c * π.E f :=
  π.smul c f

theorem law_sum {ι : Type*} (π : Law T) (s : Finset ι) (f : ι → T → ℝ) :
    π.E (fun z => ∑ i ∈ s, f i z) = ∑ i ∈ s, π.E (f i) := by
  letI : Expectation ℝ T := π
  exact E_sum s f

theorem law_congr (π : Law T) {f g : T → ℝ} (h : ∀ z, f z = g z) : π.E f = π.E g :=
  congrArg _ (funext h)

end LawOps

/-! ## Splitting the mass of repeated points -/

section Weights

variable {S : Type*} [DecidableEq S] {n : ℕ}

/-- The number of indices at which `x` takes the value `a`. -/
def mult (x : Fin n → S) (a : S) : ℕ := (univ.filter (fun k => x k = a)).card

/-- The share of index `i` in the point `a`: `1 / mult x (x i)` if `a = x i`,
and `0` otherwise. -/
noncomputable def wt (x : Fin n → S) (i : Fin n) (a : S) : ℝ :=
  if a = x i then 1 / (mult x (x i) : ℝ) else 0

/-- The total share of the indices in the point `a`: `1` on the sample, `0`
off it. -/
noncomputable def tot (x : Fin n → S) (a : S) : ℝ := ∑ i, wt x i a

theorem mult_pos (x : Fin n → S) (i : Fin n) : 0 < mult x (x i) :=
  Finset.card_pos.mpr ⟨i, by simp⟩

theorem wt_nonneg (x : Fin n → S) (i : Fin n) (a : S) : 0 ≤ wt x i a := by
  unfold wt
  split_ifs
  · positivity
  · exact le_rfl

theorem wt_eq_zero (x : Fin n → S) {i : Fin n} {a : S} (h : a ≠ x i) : wt x i a = 0 := by
  unfold wt
  rw [if_neg h]

theorem wt_self_sum (x : Fin n → S) (i : Fin n) : ∑ k, wt x i (x k) = 1 := by
  have hm : (0 : ℝ) < mult x (x i) := Nat.cast_pos.mpr (mult_pos x i)
  unfold wt
  rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul]
  have : (univ.filter (fun k => x k = x i)).card = mult x (x i) := rfl
  rw [this]
  field_simp

theorem tot_at (x : Fin n → S) (k : Fin n) : tot x (x k) = 1 := by
  have hm : (0 : ℝ) < mult x (x k) := Nat.cast_pos.mpr (mult_pos x k)
  unfold tot wt
  have h : ∀ i, (if x k = x i then 1 / (mult x (x i) : ℝ) else 0)
      = if x i = x k then 1 / (mult x (x k) : ℝ) else 0 := by
    intro i
    by_cases hi : x i = x k
    · rw [if_pos hi.symm, if_pos hi, hi]
    · rw [if_neg (Ne.symm hi), if_neg hi]
  rw [Finset.sum_congr rfl (fun i _ => h i), Finset.sum_ite, Finset.sum_const_zero, add_zero,
    Finset.sum_const, nsmul_eq_mul]
  have : (univ.filter (fun i => x i = x k)).card = mult x (x k) := rfl
  rw [this]
  field_simp

theorem tot_nonneg (x : Fin n → S) (a : S) : 0 ≤ tot x a :=
  Finset.sum_nonneg (fun i _ => wt_nonneg x i a)

theorem tot_le_one (x : Fin n → S) (a : S) : tot x a ≤ 1 := by
  by_cases ha : ∃ k, x k = a
  · obtain ⟨k, rfl⟩ := ha
    exact (tot_at x k).le
  · push_neg at ha
    have : tot x a = 0 := by
      unfold tot
      exact Finset.sum_eq_zero (fun i _ => wt_eq_zero x (Ne.symm (ha i)))
    rw [this]
    exact zero_le_one

end Weights

/-! ## The coupling matrix of a coupling of two empirical laws -/

section Matrix

variable {S : Type*} [DecidableEq S] {n : ℕ} (hn : 0 < n) {x y : Fin n → S}

/-- A coupling of two empirical laws puts no mass off the second sample. -/
theorem E_mul_tot_snd {π : Law (S × S)} (hπ : IsCoupling π (emp hn x) (emp hn y))
    {g : S → ℝ} (hg0 : ∀ a, 0 ≤ g a) (hg1 : ∀ a, g a ≤ 1) :
    π.E (fun z => g z.1 * tot y z.2) = π.E (fun z => g z.1) := by
  have h1 : π.E (fun z => 1 - tot y z.2) = 0 := by
    rw [hπ.2 (fun b => 1 - tot y b)]
    show (∑ k, (1 - tot y (y k))) / n = 0
    simp only [tot_at, sub_self, Finset.sum_const_zero, zero_div]
  have hle : π.E (fun z => g z.1 * (1 - tot y z.2)) ≤ 0 := by
    rw [← h1]
    exact π.mono (fun z => mul_le_of_le_one_left (sub_nonneg.mpr (tot_le_one y z.2)) (hg1 z.1))
  have hge : 0 ≤ π.E (fun z => g z.1 * (1 - tot y z.2)) :=
    law_nonneg π (fun z => mul_nonneg (hg0 _) (sub_nonneg.mpr (tot_le_one y z.2)))
  have hsplit : π.E (fun z => g z.1 * tot y z.2)
      = π.E (fun z => g z.1) - π.E (fun z => g z.1 * (1 - tot y z.2)) := by
    rw [← law_sub]
    exact law_congr π (fun z => by ring)
  rw [hsplit]
  linarith

/-- A coupling of two empirical laws puts no mass off the first sample. -/
theorem E_mul_tot_fst {π : Law (S × S)} (hπ : IsCoupling π (emp hn x) (emp hn y))
    {g : S → ℝ} (hg0 : ∀ a, 0 ≤ g a) (hg1 : ∀ a, g a ≤ 1) :
    π.E (fun z => tot x z.1 * g z.2) = π.E (fun z => g z.2) := by
  have h := E_mul_tot_snd hn (swapLaw_isCoupling hπ) hg0 hg1
  have e1 : π.E (fun z => tot x z.1 * g z.2) = (swapLaw π).E (fun z => g z.1 * tot x z.2) :=
    law_congr π (fun z => mul_comm _ _)
  rw [e1, h]
  rfl

/-- The coupling matrix `Mᵢⱼ = E_π[wᵢ(u) w'ⱼ(w)]`. -/
noncomputable def cmat (π : Law (S × S)) (x y : Fin n → S) : Matrix (Fin n) (Fin n) ℝ :=
  fun i j => π.E (fun z => wt x i z.1 * wt y j z.2)

theorem wt_le_one (x : Fin n → S) (i : Fin n) (a : S) : wt x i a ≤ 1 := by
  have h : wt x i a ≤ tot x a :=
    Finset.single_le_sum (f := fun k => wt x k a) (fun k _ => wt_nonneg x k a)
      (Finset.mem_univ i)
  exact h.trans (tot_le_one x a)

theorem cmat_row {π : Law (S × S)} (hπ : IsCoupling π (emp hn x) (emp hn y)) (i : Fin n) :
    ∑ j, cmat π x y i j = 1 / n := by
  unfold cmat
  rw [← law_sum]
  have e : π.E (fun z => ∑ j, wt x i z.1 * wt y j z.2) = π.E (fun z => wt x i z.1 * tot y z.2) :=
    law_congr π (fun z => by unfold tot; rw [Finset.mul_sum])
  rw [e, E_mul_tot_snd hn hπ (wt_nonneg x i) (wt_le_one x i), hπ.1 (wt x i)]
  show (∑ k, wt x i (x k)) / n = 1 / n
  rw [wt_self_sum]

theorem cmat_col {π : Law (S × S)} (hπ : IsCoupling π (emp hn x) (emp hn y)) (j : Fin n) :
    ∑ i, cmat π x y i j = 1 / n := by
  unfold cmat
  rw [← law_sum]
  have e : π.E (fun z => ∑ i, wt x i z.1 * wt y j z.2) = π.E (fun z => tot x z.1 * wt y j z.2) :=
    law_congr π (fun z => by unfold tot; rw [Finset.sum_mul])
  rw [e, E_mul_tot_fst hn hπ (wt_nonneg y j) (wt_le_one y j), hπ.2 (wt y j)]
  show (∑ k, wt y j (y k)) / n = 1 / n
  rw [wt_self_sum]

theorem cmat_mem_doublyStochastic {π : Law (S × S)} (hπ : IsCoupling π (emp hn x) (emp hn y)) :
    ((n : ℝ) • cmat π x y) ∈ doublyStochastic ℝ (Fin n) := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  rw [mem_doublyStochastic_iff_sum]
  refine ⟨fun i j => ?_, fun i => ?_, fun j => ?_⟩
  · simp only [Matrix.smul_apply, smul_eq_mul]
    exact mul_nonneg (Nat.cast_nonneg n)
      (law_nonneg π (fun z => mul_nonneg (wt_nonneg x i _) (wt_nonneg y j _)))
  · simp only [Matrix.smul_apply, smul_eq_mul]
    rw [← Finset.mul_sum, cmat_row hn hπ]
    field_simp
  · simp only [Matrix.smul_apply, smul_eq_mul]
    rw [← Finset.mul_sum, cmat_col hn hπ]
    field_simp

end Matrix

/-! ## The identity `D² = W₂²(μ_n, ν_n)` -/

section Identity

variable {S : Type*} [NormedAddCommGroup S] {n : ℕ} (hn : 0 < n)

/-- The coupling of two empirical laws carried by the bijection `σ`. -/
noncomputable def assignLaw (x y : Fin n → S) (σ : Equiv.Perm (Fin n)) : Law (S × S) :=
  emp hn (fun i => (x i, y (σ i)))

omit [NormedAddCommGroup S] in
theorem assignLaw_isCoupling (x y : Fin n → S) (σ : Equiv.Perm (Fin n)) :
    IsCoupling (assignLaw hn x y σ) (emp hn x) (emp hn y) := by
  refine ⟨fun f => rfl, fun f => ?_⟩
  show (∑ i, f (y (σ i))) / n = (∑ i, f (y i)) / n
  rw [Equiv.sum_comp σ (fun i => f (y i))]

theorem tcost_assignLaw (x y : Fin n → S) (σ : Equiv.Perm (Fin n)) :
    tcost (assignLaw hn x y σ) = Assignment.cost x y σ / n := rfl

/-- **Upper bound.** Every bijection bounds the `W₂²` of the empirical laws. -/
theorem w2sq_emp_le_cost (x y : Fin n → S) (σ : Equiv.Perm (Fin n)) :
    w2sq (emp hn x) (emp hn y) ≤ Assignment.cost x y σ / n := by
  rw [← tcost_assignLaw hn]
  exact w2sq_le_tcost (assignLaw_isCoupling hn x y σ)

theorem cost_wt [DecidableEq S] (x y : Fin n → S) (i j : Fin n) (a b : S) :
    ‖a - b‖ ^ 2 * (wt x i a * wt y j b) = ‖x i - y j‖ ^ 2 * (wt x i a * wt y j b) := by
  by_cases ha : a = x i
  · by_cases hb : b = y j
    · rw [ha, hb]
    · rw [wt_eq_zero y hb]; ring
  · rw [wt_eq_zero x ha]; ring

/-- **Lower bound.** Every coupling of the two empirical laws costs at least
the minimal assignment cost. -/
theorem D2_le_tcost {x y : Fin n → S} {π : Law (S × S)}
    (hπ : IsCoupling π (emp hn x) (emp hn y)) : D2 x y ≤ tcost π := by
  classical
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  set C : Matrix (Fin n) (Fin n) ℝ := fun i j => ‖x i - y j‖ ^ 2 with hC
  set M := cmat π x y with hM
  -- the cost of `π` is at least the cost of the plan `M`
  have hplan : Kantorovich.planCost C M ≤ tcost π := by
    have e : Kantorovich.planCost C M
        = π.E (fun z => ‖z.1 - z.2‖ ^ 2 * (tot x z.1 * tot y z.2)) := by
      have pt : ∀ z : S × S, ‖z.1 - z.2‖ ^ 2 * (tot x z.1 * tot y z.2)
          = ∑ i, ∑ j, C i j * (wt x i z.1 * wt y j z.2) := by
        intro z
        unfold tot
        rw [Finset.sum_mul_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl (fun j _ => cost_wt x y i j z.1 z.2)
      rw [law_congr π pt, law_sum]
      unfold Kantorovich.planCost
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [law_sum]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      rw [law_mul_left, mul_comm]
      rfl
    rw [e]
    apply π.mono
    intro z
    have h0 : 0 ≤ tot x z.1 * tot y z.2 := mul_nonneg (tot_nonneg x _) (tot_nonneg y _)
    have h1 : tot x z.1 * tot y z.2 ≤ 1 := by
      calc tot x z.1 * tot y z.2 ≤ 1 * 1 :=
            mul_le_mul (tot_le_one x _) (tot_le_one y _) (tot_nonneg y _) zero_le_one
        _ = 1 := one_mul 1
    exact mul_le_of_le_one_right (sq_nonneg _) h1
  -- Birkhoff: the plan `n M` is dominated by a permutation
  obtain ⟨σ, hσ⟩ := Kantorovich.integral_optimum C _ (cmat_mem_doublyStochastic hn hπ)
  have hscale : Kantorovich.planCost C ((n : ℝ) • M) = n * Kantorovich.planCost C M := by
    unfold Kantorovich.planCost
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    simp only [Matrix.smul_apply, smul_eq_mul]
    ring
  have hassign : Kantorovich.assignCost C σ = Assignment.cost x y σ := rfl
  rw [hscale, hassign] at hσ
  calc D2 x y = mincost x y / n := rfl
    _ ≤ Assignment.cost x y σ / n :=
        div_le_div_of_nonneg_right (mincost_le x y σ) hn'.le
    _ ≤ Kantorovich.planCost C M := by
        rw [div_le_iff₀ hn']
        linarith
    _ ≤ tcost π := hplan

/-- **The plug-in distance is the Wasserstein distance of the empirical
measures** (§3.1, §3.8): `W₂²(μ_n, ν_n) = D²(X, Y)`, the infimum over all
couplings being attained by an optimal assignment. -/
theorem w2sq_emp_eq_D2 (x y : Fin n → S) : w2sq (emp hn x) (emp hn y) = D2 x y := by
  obtain ⟨σ, hσ⟩ := exists_isOptimal x y
  apply le_antisymm
  · calc w2sq (emp hn x) (emp hn y) ≤ Assignment.cost x y σ / n := w2sq_emp_le_cost hn x y σ
      _ = D2 x y := by rw [D2, mincost_eq_of_isOptimal hσ]
  · exact le_w2sq ⟨_, assignLaw_isCoupling hn x y σ⟩ (fun π hπ => D2_le_tcost hn hπ)

end Identity

/-! ## Lemma 2 and Proposition 13 -/

section Pushforward

variable {Z S : Type*} [NormedAddCommGroup S]

/-- The image law `g#Σ` of a law on a latent space. -/
noncomputable def image (g : Z → S) (P : Law Z) : Law S where
  E f := P.E (fun z => f (g z))
  mono h := P.mono (fun z => h (g z))
  add := P.add
  const c := P.const c
  smul c f := P.smul c (fun z => f (g z))

omit [NormedAddCommGroup S] in
/-- **Lemma 2, the coupling.** The image of a coupling `π` of `Σ` and `Σ'`
under `g ⊗ g` is a coupling of `g#Σ` and `g#Σ'`. -/
theorem pushforward_coupling (g : Z → S) {Sg Sg' : Law Z} {π : Law (Z × Z)}
    (hπ : IsCoupling π Sg Sg') :
    IsCoupling (image (Prod.map g g) π) (image g Sg) (image g Sg') :=
  ⟨fun f => hπ.1 (fun z => f (g z)), fun f => hπ.2 (fun z => f (g z))⟩

/-- **Lemma 2, the bound.**
`W₂²(g#Σ, g#Σ') ≤ E_π ‖g(z) - g(z')‖²` for every coupling `π` of `Σ`, `Σ'`. -/
theorem pushforward_bound (g : Z → S) {Sg Sg' : Law Z} {π : Law (Z × Z)}
    (hπ : IsCoupling π Sg Sg') :
    w2sq (image g Sg) (image g Sg') ≤ π.E (fun w => ‖g w.1 - g w.2‖ ^ 2) :=
  w2sq_le_tcost (pushforward_coupling g hπ)

variable {n : ℕ} (hn : 0 < n)

/-- **Proposition 13, decoded latent samples.** For latent points `z`, `z'`,
any decoder `g` and any bijection `σ` (in particular an optimal assignment
for the latent cost), `W₂²` of the decoded empirical laws is at most
`(1/n) Σᵢ ‖g(zᵢ) - g(z'_σ(i))‖²`. -/
theorem ppc_decoded (g : Z → S) (z z' : Fin n → Z) (σ : Equiv.Perm (Fin n)) :
    w2sq (emp hn (fun i => g (z i))) (emp hn (fun i => g (z' i)))
      ≤ (∑ i, ‖g (z i) - g (z' (σ i))‖ ^ 2) / n :=
  w2sq_emp_le_cost hn _ _ σ

/-- **Proposition 13, the direct bound.** For observations `x` (with `σ` an
optimal assignment between their encodings and the latent draws `z'`, or any
bijection), `W₂²(μ_n, (1/n) Σ δ_{g(z'ᵢ)}) ≤ (1/n) Σᵢ ‖xᵢ - g(z'_σ(i))‖²`. -/
theorem ppc_direct (x : Fin n → S) (g : Z → S) (z' : Fin n → Z) (σ : Equiv.Perm (Fin n)) :
    w2sq (emp hn x) (emp hn (fun i => g (z' i)))
      ≤ (∑ i, ‖x i - g (z' (σ i))‖ ^ 2) / n :=
  w2sq_emp_le_cost hn _ _ σ

end Pushforward

end Empirical
end CertgenBridge
