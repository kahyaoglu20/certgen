import BridgeAssignment
import BridgeExpectation
import Mathlib.Topology.Order.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Topology.Algebra.Order.Field
import Mathlib.Topology.Algebra.Monoid

/-!
# The measurement bracket and the target off the family (Propositions 5, 6, 9, 12)

A **law** on a space `S` is an expectation functional on `S`, an
`Expectation ℝ S` with the four laws of the core; a probability measure is
one wherever the integrals exist. A **coupling** of two laws `P` and `Q` is a
law on `S × S` whose marginals are `P` and `Q`, and the squared Wasserstein
distance `w2sq P Q` is the infimum of the transport cost `E ‖u - w‖²` over
couplings.

* **Proposition 5, upper bound** (`w2sq_le_E_D2`). For random samples `X`
  and `Y` whose expected empirical laws are `P` and `Q` (each point has law
  `P`, respectively `Q`; no independence is needed), the expected squared
  plug-in distance is at least `w2sq P Q`: the mixture over the samples of
  the couplings defined by any assignments is a coupling of `P` and `Q`
  (`mixture_isCoupling`).
* **Proposition 5, one-sample term** (`one_sample_bound`). With an
  independent second sample, written as an iterated expectation,
  `E W₂²(μₙ, P) ≤ φ₂,P(n)`.
* **Proposition 5, lower bound** (`bracket_lower`), from the triangle
  inequality of `W₂` through the two laws, which is a hypothesis here (the
  gluing lemma, see Villani 2009), and Minkowski's inequality
  (`BridgeExpectation.lean`).
* **Proposition 12** (`statistical_term_bound`): `E S² ≤ φ₂(N)`.
* **Proposition 6** (`target_bounds`, `target_tendsto`,
  `target_le_of_bias_le`, `target_family`).
* **Proposition 9 (i)** (`equivalence_level_step`,
  `equivalence_asymptotic_level`, `upper_bound_asymptotic_coverage`): the
  finite-sample step, and the asymptotic level of the test and coverage of
  the upper confidence bound under the hypotheses of the statement, the
  asymptotic normality of the statistic and the consistency of `σ̂`.
* **Proposition 9 (ii)** (`debiased_asymptotic_level`,
  `debiased_asymptotic_level_family`, `floor_error_of_L2`): the debiased test
  with estimated floors has asymptotic level `α` when the correction is exact
  in expectation, as on the scalar-affine family, and its error is
  `o_P(σ)`; an error that is `o(n^{-1/2})` in `L²` (Lemma 1 (ii)) is.
  Proposition 9 (iii), for laws on a bounded set, is in
  `BridgeConcentration.lean`.

In the asymptotic statements the statistic at size `n` lives on a probability
space `Ω n` of its own, so that finite spaces that grow with `n` are models;
a single space for all sizes is the special case of a constant sequence.
-/

open Filter Topology

namespace CertgenBridge
namespace Bracket

open Certgen CertgenBridge.Expect CertgenBridge.Assignment

/-! ## Laws and couplings -/

/-- A law on `S`: an expectation functional with the four laws of the core. -/
abbrev Law (S : Type*) := Expectation ℝ S

variable {S : Type*}

/-- `π` is a coupling of `P` and `Q`: its marginals are `P` and `Q`. -/
def IsCoupling (π : Law (S × S)) (P Q : Law S) : Prop :=
  (∀ f : S → ℝ, π.E (fun z => f z.1) = P.E f) ∧ (∀ f : S → ℝ, π.E (fun z => f z.2) = Q.E f)

theorem law_nonneg (π : Law S) {f : S → ℝ} (h : ∀ z, 0 ≤ f z) : 0 ≤ π.E f := by
  have := π.mono (f := fun _ => (0 : ℝ)) (g := f) h
  rwa [π.const] at this

/-- The law of the swapped pair. -/
noncomputable def swapLaw (π : Law (S × S)) : Law (S × S) where
  E h := π.E (fun z => h z.swap)
  mono hfg := π.mono (fun z => hfg z.swap)
  add := π.add
  const c := π.const c
  smul c f := π.smul c (fun z => f z.swap)

theorem swapLaw_isCoupling {π : Law (S × S)} {P Q : Law S} (h : IsCoupling π P Q) :
    IsCoupling (swapLaw π) Q P :=
  ⟨fun f => h.2 f, fun f => h.1 f⟩

/-- The empirical law of a sample of `n > 0` points. -/
noncomputable def emp {n : ℕ} (hn : 0 < n) (x : Fin n → S) : Law S where
  E f := (∑ i, f (x i)) / n
  mono hfg := div_le_div_of_nonneg_right (Finset.sum_le_sum (fun i _ => hfg (x i)))
    (Nat.cast_nonneg n)
  add := by
    intro f g
    show (∑ i, (f (x i) + g (x i))) / n = (∑ i, f (x i)) / n + (∑ i, g (x i)) / n
    rw [Finset.sum_add_distrib, add_div]
  const c := by
    show (∑ _i : Fin n, c) / n = c
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
    field_simp
  smul c f := by
    show (∑ i, c * f (x i)) / n = c * ((∑ i, f (x i)) / n)
    rw [← Finset.mul_sum, mul_div_assoc]

section Mixture

variable {Ω : Type*} [Expectation ℝ Ω]

/-- The mixture over the samples of the couplings defined by the assignments
`σ ω`: `E h = E_ω[(1/n) Σᵢ h(Xᵢ, Y_σ(i))]`. -/
noncomputable def mixture {n : ℕ} (hn : 0 < n) (X Y : Ω → Fin n → S)
    (σ : Ω → Equiv.Perm (Fin n)) : Law (S × S) where
  E h := Expect.E (fun ω => (emp hn (fun i => (X ω i, Y ω (σ ω i)))).E h)
  mono hfg := E_mono (fun ω => (emp hn _).mono hfg)
  add := by
    intro f g
    rw [← E_add]
    exact E_congr (fun ω => (emp hn _).add)
  const c := by
    show Expect.E (fun ω => (emp hn (fun i => (X ω i, Y ω (σ ω i)))).E (fun _ => c)) = c
    rw [E_congr (fun ω => (emp hn (fun i => (X ω i, Y ω (σ ω i)))).const c), E_const]
  smul c f := by
    rw [← E_mul_left]
    exact E_congr (fun ω => (emp hn _).smul c f)

/-- The expected empirical law of a random sample is `P`. -/
def ExpectedEmpirical {n : ℕ} (hn : 0 < n) (X : Ω → Fin n → S) (P : Law S) : Prop :=
  ∀ f : S → ℝ, Expect.E (fun ω => (emp hn (X ω)).E f) = P.E f

/-- **The mixture of assignment couplings is a coupling** of the expected
empirical laws. -/
theorem mixture_isCoupling {n : ℕ} (hn : 0 < n) {X Y : Ω → Fin n → S}
    (σ : Ω → Equiv.Perm (Fin n)) {P Q : Law S} (hX : ExpectedEmpirical hn X P)
    (hY : ExpectedEmpirical hn Y Q) : IsCoupling (mixture hn X Y σ) P Q := by
  constructor
  · intro f
    exact hX f
  · intro f
    rw [← hY f]
    apply E_congr
    intro ω
    show (∑ i, f (Y ω (σ ω i))) / n = (∑ i, f (Y ω i)) / n
    rw [Equiv.sum_comp (σ ω) (fun j => f (Y ω j))]

/-- Two random samples with expected empirical laws `P` and `Q` give a
coupling, so the infimum below is over a non-empty set. -/
theorem exists_coupling {n : ℕ} (hn : 0 < n) {X Y : Ω → Fin n → S} {P Q : Law S}
    (hX : ExpectedEmpirical hn X P) (hY : ExpectedEmpirical hn Y Q) :
    ∃ π, IsCoupling π P Q :=
  ⟨mixture hn X Y (fun _ => 1), mixture_isCoupling hn _ hX hY⟩

end Mixture

/-! ## The transport distance -/

section Metric

variable [NormedAddCommGroup S]

/-- The transport cost `E ‖u - w‖²` of a law on pairs. -/
noncomputable def tcost (π : Law (S × S)) : ℝ := π.E (fun z => ‖z.1 - z.2‖ ^ 2)

/-- The squared Wasserstein distance: the infimum of the transport cost over
couplings. -/
noncomputable def w2sq (P Q : Law S) : ℝ := sInf (tcost '' {π | IsCoupling π P Q})

theorem tcost_nonneg (π : Law (S × S)) : 0 ≤ tcost π :=
  law_nonneg π (fun _ => sq_nonneg _)

theorem w2sq_bddBelow (P Q : Law S) : BddBelow (tcost '' {π | IsCoupling π P Q}) :=
  ⟨0, by rintro _ ⟨π, -, rfl⟩; exact tcost_nonneg π⟩

/-- Every coupling bounds the distance from above. -/
theorem w2sq_le_tcost {P Q : Law S} {π : Law (S × S)} (h : IsCoupling π P Q) :
    w2sq P Q ≤ tcost π :=
  csInf_le (w2sq_bddBelow P Q) ⟨π, h, rfl⟩

/-- A lower bound on the cost of every coupling bounds the distance from
below, once one coupling exists. -/
theorem le_w2sq {P Q : Law S} {c : ℝ} (hne : ∃ π, IsCoupling π P Q)
    (h : ∀ π, IsCoupling π P Q → c ≤ tcost π) : c ≤ w2sq P Q := by
  obtain ⟨π₀, h₀⟩ := hne
  exact le_csInf ⟨tcost π₀, π₀, h₀, rfl⟩ (by rintro _ ⟨π, hπ, rfl⟩; exact h π hπ)

theorem w2sq_nonneg (P Q : Law S) (hne : ∃ π, IsCoupling π P Q) : 0 ≤ w2sq P Q :=
  le_w2sq hne (fun π _ => tcost_nonneg π)

theorem tcost_swapLaw (π : Law (S × S)) : tcost (swapLaw π) = tcost π := by
  show π.E (fun z => ‖z.swap.1 - z.swap.2‖ ^ 2) = π.E (fun z => ‖z.1 - z.2‖ ^ 2)
  congr 1
  funext z
  rw [Prod.fst_swap, Prod.snd_swap, norm_sub_rev]

/-- The distance is symmetric. -/
theorem w2sq_comm (P Q : Law S) : w2sq P Q = w2sq Q P := by
  have key : ∀ P Q : Law S,
      tcost '' {π | IsCoupling π P Q} ⊆ tcost '' {π | IsCoupling π Q P} := by
    rintro P Q _ ⟨π, hπ, rfl⟩
    exact ⟨swapLaw π, swapLaw_isCoupling hπ, tcost_swapLaw π⟩
  unfold w2sq
  rw [Set.Subset.antisymm (key P Q) (key Q P)]

/-- The diagonal coupling `(Y, Y)` of a law with itself. -/
noncomputable def diagLaw (P : Law S) : Law (S × S) where
  E h := P.E (fun y => h (y, y))
  mono h := P.mono (fun y => h (y, y))
  add := P.add
  const c := P.const c
  smul c f := P.smul c (fun y => f (y, y))

/-- **`W₂(P, P) = 0`**, by the diagonal coupling (Proposition 1). -/
theorem w2sq_self (P : Law S) : w2sq P P = 0 := by
  have hc : IsCoupling (diagLaw P) P P := ⟨fun _ => rfl, fun _ => rfl⟩
  apply le_antisymm
  · calc w2sq P P ≤ tcost (diagLaw P) := w2sq_le_tcost hc
      _ = 0 := by
        show P.E (fun y => ‖y - y‖ ^ 2) = 0
        simp only [sub_self, norm_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true,
          zero_pow]
        exact P.const 0
  · exact w2sq_nonneg P P ⟨diagLaw P, hc⟩

/-- The squared plug-in distance `D²(x, y)` between two samples of `n` points. -/
noncomputable def D2 {n : ℕ} (x y : Fin n → S) : ℝ := mincost x y / n

theorem D2_nonneg {n : ℕ} (x y : Fin n → S) : 0 ≤ D2 x y :=
  div_nonneg (mincost_nonneg x y) (Nat.cast_nonneg n)

theorem cost_inv {n : ℕ} (a b : Fin n → S) (τ : Equiv.Perm (Fin n)) :
    Assignment.cost a b τ = Assignment.cost b a τ⁻¹ := by
  unfold Assignment.cost
  rw [← Equiv.sum_comp τ⁻¹ (fun i => ‖a i - b (τ i)‖ ^ 2)]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [Equiv.Perm.apply_inv_self, norm_sub_rev]

/-- The plug-in distance is symmetric in the two samples. -/
theorem mincost_comm {n : ℕ} (x y : Fin n → S) : mincost x y = mincost y x := by
  apply le_antisymm
  · obtain ⟨ρ, hρ⟩ := exists_isOptimal y x
    rw [mincost_eq_of_isOptimal hρ, cost_inv y x ρ]
    exact mincost_le x y ρ⁻¹
  · obtain ⟨σ, hσ⟩ := exists_isOptimal x y
    rw [mincost_eq_of_isOptimal hσ, cost_inv x y σ]
    exact mincost_le y x σ⁻¹

theorem D2_comm {n : ℕ} (x y : Fin n → S) : D2 x y = D2 y x := by
  unfold D2
  rw [mincost_comm]

section MixtureCost

variable {Ω : Type*} [Expectation ℝ Ω]

theorem tcost_mixture {n : ℕ} (hn : 0 < n) (X Y : Ω → Fin n → S)
    (σ : Ω → Equiv.Perm (Fin n)) :
    tcost (mixture hn X Y σ) = Expect.E (fun ω => Assignment.cost (X ω) (Y ω) (σ ω) / n) := rfl

/-- **Proposition 5, upper bound.** `W₂²(P, Q) ≤ E D²(X, Y)` whenever the
expected empirical laws of `X` and `Y` are `P` and `Q`. -/
theorem w2sq_le_E_D2 {n : ℕ} (hn : 0 < n) {X Y : Ω → Fin n → S} {P Q : Law S}
    (hX : ExpectedEmpirical hn X P) (hY : ExpectedEmpirical hn Y Q) :
    w2sq P Q ≤ Expect.E (fun ω => D2 (X ω) (Y ω)) := by
  have hopt : ∀ ω, ∃ σ, IsOptimal (X ω) (Y ω) σ := fun ω => exists_isOptimal _ _
  choose σ hσ using hopt
  calc w2sq P Q ≤ tcost (mixture hn X Y σ) := w2sq_le_tcost (mixture_isCoupling hn σ hX hY)
    _ = Expect.E (fun ω => D2 (X ω) (Y ω)) := by
      rw [tcost_mixture]
      apply E_congr
      intro ω
      rw [D2, mincost_eq_of_isOptimal (hσ ω)]

end MixtureCost

/-! ## The one-sample term -/

/-- **Proposition 5, one-sample term.** Let `X` be a sample on `Ω₁` and `X'`
a sample on `Ω₂` whose expected empirical law is `P`; the floor of `P` is the
iterated expectation `φ₂ = E₁ E₂ D²(X, X')`, the expectation over two
independent samples. Then `E₁ W₂²(μₙ(X), P) ≤ φ₂`. -/
theorem one_sample_bound {Ω₁ Ω₂ : Type*} [Expectation ℝ Ω₁] [Expectation ℝ Ω₂]
    {n : ℕ} (hn : 0 < n) (X : Ω₁ → Fin n → S) {X' : Ω₂ → Fin n → S} {P : Law S}
    (hX' : ExpectedEmpirical hn X' P) :
    Expect.E (fun ω₁ => w2sq (emp hn (X ω₁)) P)
      ≤ Expect.E (fun ω₁ => Expect.E (fun ω₂ => D2 (X ω₁) (X' ω₂))) := by
  apply E_mono
  intro ω₁
  have hconst : ExpectedEmpirical (Ω := Ω₂) hn (fun _ => X ω₁) (emp hn (X ω₁)) :=
    fun _ => E_const _
  exact w2sq_le_E_D2 hn hconst hX'

/-- **Proposition 12, the statistical term.** `E S² ≤ φ₂(N)` with
`S² = W₂²(Υ, Υ_N)`: the same bound with the arguments in the paper's order. -/
theorem statistical_term_bound {Ω₁ Ω₂ : Type*} [Expectation ℝ Ω₁] [Expectation ℝ Ω₂]
    {n : ℕ} (hn : 0 < n) (X : Ω₁ → Fin n → S) {X' : Ω₂ → Fin n → S} {P : Law S}
    (hX' : ExpectedEmpirical hn X' P) :
    Expect.E (fun ω₁ => w2sq P (emp hn (X ω₁)))
      ≤ Expect.E (fun ω₁ => Expect.E (fun ω₂ => D2 (X ω₁) (X' ω₂))) := by
  rw [E_congr (fun ω₁ => w2sq_comm P (emp hn (X ω₁)))]
  exact one_sample_bound hn X hX'

end Metric

/-! ## The lower bound -/

section Lower

variable {Ω : Type*} [Expectation ℝ Ω]

/-- **Proposition 5, lower bound.** Let `D ω = D(X, Y)` be the plug-in
distance, `a ω = W₂(μₙ, P)`, `c ω = W₂(Q, νₙ)` and `W = W₂(P, Q)`. If
`D ≤ a + W + c` (the triangle inequality of `W₂`, a hypothesis here) and the
two one-sample terms are at most the floors (`one_sample_bound`), then
`(E D²)^{1/2} - φ₂,P^{1/2} - φ₂,Q^{1/2} ≤ W`. -/
theorem bracket_lower {D a c : Ω → ℝ} {W φP φQ : ℝ} (hW : 0 ≤ W)
    (hD : ∀ ω, 0 ≤ D ω) (htri : ∀ ω, D ω ≤ a ω + W + c ω)
    (hP : Expect.E (fun ω => a ω ^ 2) ≤ φP) (hQ : Expect.E (fun ω => c ω ^ 2) ≤ φQ) :
    √(Expect.E (fun ω => D ω ^ 2)) - √φP - √φQ ≤ W := by
  have h1 : Expect.E (fun ω => D ω ^ 2) ≤ Expect.E (fun ω => (a ω + (W + c ω)) ^ 2) := by
    apply E_mono
    intro ω
    have h0 := hD ω
    have h2 : D ω ≤ a ω + (W + c ω) := by linarith [htri ω]
    exact pow_le_pow_left₀ h0 h2 2
  have h2 := sqrt_E_add_sq_le (Ω := Ω) a (fun ω => W + c ω)
  have h3 := sqrt_E_add_sq_le (Ω := Ω) (fun _ => W) c
  have hWW : √(Expect.E (fun _ : Ω => W ^ 2)) = W := by
    rw [E_const, Real.sqrt_sq hW]
  rw [hWW] at h3
  have h4 : √(Expect.E (fun ω => D ω ^ 2)) ≤ √(Expect.E (fun ω => a ω ^ 2)) + (W +
      √(Expect.E (fun ω => c ω ^ 2))) :=
    le_trans (Real.sqrt_le_sqrt h1) (le_trans h2 (by linarith))
  have h5 := Real.sqrt_le_sqrt hP
  have h6 := Real.sqrt_le_sqrt hQ
  linarith

end Lower

/-! ## Proposition 6: the target off the family -/

/-- **Proposition 6 (i).** With `b = E D² - W² ≥ 0` (the upper bound of the
bracket) and `(E D²)^{1/2} ≤ W + s` (its lower bound), the target
`θ = E D² - g` satisfies `-g ≤ θ - W² ≤ 2 W s + s² - g`. -/
theorem target_bounds {W m φP φQ : ℝ} (hup : W ^ 2 ≤ m)
    (hlow : √m ≤ W + (√φP + √φQ)) :
    -√(φP * φQ) ≤ (m - √(φP * φQ)) - W ^ 2 ∧
      (m - √(φP * φQ)) - W ^ 2
        ≤ 2 * W * (√φP + √φQ) + (√φP + √φQ) ^ 2 - √(φP * φQ) := by
  have hm0 : 0 ≤ m := le_trans (sq_nonneg W) hup
  refine ⟨by linarith, ?_⟩
  have hsq : m ≤ (W + (√φP + √φQ)) ^ 2 := by
    have := pow_le_pow_left₀ (Real.sqrt_nonneg m) hlow 2
    rwa [Real.sq_sqrt hm0] at this
  nlinarith

/-- **Proposition 6 (i), the limit.** If the bracket holds at every size and
both floors tend to zero, the target tends to `W²`. -/
theorem target_tendsto {W : ℝ} {m φP φQ : ℕ → ℝ}
    (hup : ∀ k, W ^ 2 ≤ m k) (hlow : ∀ k, √(m k) ≤ W + (√(φP k) + √(φQ k)))
    (hP : Tendsto φP atTop (𝓝 0)) (hQ : Tendsto φQ atTop (𝓝 0)) :
    Tendsto (fun k => m k - √(φP k * φQ k)) atTop (𝓝 (W ^ 2)) := by
  have hg : Tendsto (fun k => √(φP k * φQ k)) atTop (𝓝 0) := by
    simpa using (hP.mul hQ).sqrt
  have hsP : Tendsto (fun k => √(φP k)) atTop (𝓝 0) := by
    simpa using hP.sqrt
  have hsQ : Tendsto (fun k => √(φQ k)) atTop (𝓝 0) := by
    simpa using hQ.sqrt
  have hs : Tendsto (fun k => √(φP k) + √(φQ k)) atTop (𝓝 0) := by
    simpa using hsP.add hsQ
  have hlower : Tendsto (fun k => W ^ 2 - √(φP k * φQ k)) atTop (𝓝 (W ^ 2)) := by
    simpa using (tendsto_const_nhds (x := W ^ 2)).sub hg
  have hupper : Tendsto (fun k => W ^ 2 + (2 * W * (√(φP k) + √(φQ k))
      + (√(φP k) + √(φQ k)) ^ 2 - √(φP k * φQ k))) atTop (𝓝 (W ^ 2)) := by
    have := (tendsto_const_nhds (x := W ^ 2)).add
      ((((tendsto_const_nhds (x := 2 * W)).mul hs).add (hs.pow 2)).sub hg)
    simpa using this
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le hlower hupper (fun k => ?_) (fun k => ?_)
  · have := (target_bounds (hup k) (hlow k)).1
    show W ^ 2 - √(φP k * φQ k) ≤ m k - √(φP k * φQ k)
    linarith
  · have := (target_bounds (hup k) (hlow k)).2
    show m k - √(φP k * φQ k) ≤ W ^ 2 + (2 * W * (√(φP k) + √(φQ k))
      + (√(φP k) + √(φQ k)) ^ 2 - √(φP k * φQ k))
    linarith

/-- The geometric mean times the root of the ratio is the smaller floor. -/
theorem sqrt_mul_sqrt_div {a b : ℝ} (ha : 0 ≤ a) (hb : 0 < b) : √(a * b) * √(a / b) = a := by
  rw [← Real.sqrt_mul (mul_nonneg ha hb.le)]
  have : a * b * (a / b) = a ^ 2 := by field_simp; ring
  rw [this, Real.sqrt_sq ha]

/-- **Proposition 6 (ii).** If the bias is at most `C φ_min`, the target falls
short of `W²` by at least `g (1 - C r^{1/2})`, with `r = φ_min / φ_max`. -/
theorem target_le_of_bias_le {W m φP φQ C : ℝ} (hP : 0 ≤ φP) (hQ : 0 ≤ φQ)
    (hpos : 0 < max φP φQ) (hb : m - W ^ 2 ≤ C * min φP φQ) :
    (m - √(φP * φQ)) - W ^ 2
      ≤ -√(φP * φQ) * (1 - C * √(min φP φQ / max φP φQ)) := by
  have hmm : φP * φQ = min φP φQ * max φP φQ := (min_mul_max φP φQ).symm
  have hmin : 0 ≤ min φP φQ := le_min hP hQ
  have key := sqrt_mul_sqrt_div hmin hpos
  rw [hmm]
  have : -√(min φP φQ * max φP φQ) * (1 - C * √(min φP φQ / max φP φQ))
      = -√(min φP φQ * max φP φQ) + C * (√(min φP φQ * max φP φQ)
        * √(min φP φQ / max φP φQ)) := by ring
  rw [this, key]
  linarith

/-- **Proposition 6 (iii).** On the scalar-affine family the bias is
`λ φ₂,P` and the floor of `Q` is `λ² φ₂,P` (Corollary 1): then `b = C φ_min`
with `C = max(λ, 1/λ)`, `C r^{1/2} = 1`, and the target is `W²`. -/
theorem target_family {l φ W m : ℝ} (hl : 0 < l) (hφ : 0 < φ)
    (hb : m - W ^ 2 = l * φ) :
    m - W ^ 2 = max l l⁻¹ * min φ (l ^ 2 * φ) ∧
      max l l⁻¹ * √(min φ (l ^ 2 * φ) / max φ (l ^ 2 * φ)) = 1 ∧
      m - √(φ * (l ^ 2 * φ)) = W ^ 2 := by
  have hg : √(φ * (l ^ 2 * φ)) = l * φ := by
    rw [show φ * (l ^ 2 * φ) = (l * φ) ^ 2 by ring, Real.sqrt_sq (by positivity)]
  rcases le_total l 1 with h1 | h1
  · have hl21 : l ^ 2 ≤ 1 := by nlinarith
    have hl2 : l ^ 2 * φ ≤ φ := by nlinarith
    have hinv : l ≤ l⁻¹ := le_trans h1 (one_le_inv₀ hl |>.mpr h1)
    rw [min_eq_right hl2, max_eq_left hl2, max_eq_right hinv]
    refine ⟨by rw [hb]; field_simp; ring, ?_, by rw [hg]; linarith⟩
    rw [show l ^ 2 * φ / φ = l ^ 2 by field_simp, Real.sqrt_sq hl.le]
    field_simp
  · have hl21 : 1 ≤ l ^ 2 := by nlinarith
    have hl2 : φ ≤ l ^ 2 * φ := by nlinarith
    have hinv : l⁻¹ ≤ l := le_trans (inv_le_one_of_one_le₀ h1) h1
    rw [min_eq_left hl2, max_eq_right hl2, max_eq_left hinv]
    refine ⟨by rw [hb], ?_, by rw [hg]; linarith⟩
    rw [show φ / (l ^ 2 * φ) = (l⁻¹) ^ 2 by field_simp; ring, Real.sqrt_sq (by positivity)]
    field_simp

/-! ## Proposition 9: the finite-sample step -/

/-- Under the hypothesis `W₂(P, Q) ≥ δ₀`, declaring equivalence requires the
statistic to fall below its mean by the margin. -/
theorem equivalence_reject_imp {W δ₀ m d t : ℝ} (hδ : 0 ≤ δ₀) (hH0 : δ₀ ≤ W)
    (hup : W ^ 2 ≤ m) (hrej : d ≤ δ₀ ^ 2 - t) : d - m ≤ -t := by
  have : δ₀ ^ 2 ≤ W ^ 2 := pow_le_pow_left₀ hδ hH0 2
  linarith

/-- If the upper confidence bound misses `W₂²`, the statistic fell below its
mean by the margin. -/
theorem upper_bound_miss_imp {W m d t : ℝ} (hup : W ^ 2 ≤ m) (hmiss : d + t < W ^ 2) :
    d - m < -t := by
  linarith

section Prob

variable {Ω : Type*} [Expectation ℝ Ω]

/-- **Proposition 9, the finite-sample step.** Under `W₂(P, Q) ≥ δ₀` the
probability of declaring equivalence is at most the probability that `D²`
falls below its mean by `z σ̂`; the same holds for a miss of the upper
confidence bound. Only the upper bound of the bracket is used. -/
theorem equivalence_level_step {W δ₀ : ℝ} (hδ : 0 ≤ δ₀) (hH0 : δ₀ ≤ W) (D t : Ω → ℝ)
    (hup : W ^ 2 ≤ Expect.E D) :
    prb (fun ω => D ω ≤ δ₀ ^ 2 - t ω) ≤ prb (fun ω => D ω - Expect.E D ≤ -t ω) ∧
      prb (fun ω => D ω + t ω < W ^ 2) ≤ prb (fun ω => D ω - Expect.E D < -t ω) :=
  ⟨prb_mono (fun _ h => equivalence_reject_imp hδ hH0 hup h),
   prb_mono (fun _ h => upper_bound_miss_imp hup h)⟩

/-- The common step of the asymptotic statements: if `D - E D ≤ -z σ̂` and
`σ̂` is within a factor `1 ± ε₁` of `σ > 0`, the standardised statistic is at
most `-z + z ε₁`. -/
theorem standardised_le {z σ ε₁ d m s : ℝ} (hz : 0 ≤ z) (hσ : 0 < σ)
    (h : d - m ≤ -z * s) (hs : |s / σ - 1| ≤ ε₁) : (d - m) / σ ≤ -z + z * ε₁ := by
  have h1 : 1 - ε₁ ≤ s / σ := by
    have := (abs_le.mp hs).1
    linarith
  have h2 : σ * (1 - ε₁) ≤ s := by
    rw [le_div_iff₀ hσ] at h1
    linarith
  rw [div_le_iff₀ hσ]
  nlinarith [mul_le_mul_of_nonneg_left h2 hz]

/-- **Proposition 9, the asymptotic level.** Let `D n` be the statistic
`D²` at size `n` with mean at least `W₂²(P, Q) ≥ δ₀²` (the upper bound of
Proposition 5), `σ n > 0` its standard deviation and `σh n` an estimator of
it. Suppose, as in the statement, that `(D - E D)/σ` is asymptotically
standard normal and `σ̂/σ → 1` in probability. Written without a limit law,
the first is used only through its consequence at the critical value:
for every `η > 0` there is `ε > 0` with `P((D - E D)/σ ≤ -z + ε) ≤ α + η`
for all large `n`, which holds when `Φ(-z) = α` because `Φ` is continuous.
Then the probability of declaring `W₂(P, Q) < δ₀`, that is of
`D ≤ δ₀² - z σ̂`, is at most `α + η` for all large `n`, for every `η > 0`:
the test has asymptotic level `α`. -/
theorem equivalence_asymptotic_level {Ω : ℕ → Type*} [∀ n, Expectation ℝ (Ω n)]
    {W δ₀ z α : ℝ} (hδ : 0 ≤ δ₀) (hH0 : δ₀ ≤ W)
    (hz : 0 ≤ z) (D σh : (n : ℕ) → Ω n → ℝ) (σ : ℕ → ℝ) (hσ : ∀ n, 0 < σ n)
    (hup : ∀ n, W ^ 2 ≤ Expect.E (D n))
    (hnorm : ∀ η > 0, ∃ ε > 0, ∀ᶠ n in atTop,
      prb (fun ω => (D n ω - Expect.E (D n)) / σ n ≤ -z + ε) ≤ α + η)
    (hcons : ∀ ε > 0, ∀ η > 0, ∀ᶠ n in atTop,
      prb (fun ω => ε < |σh n ω / σ n - 1|) ≤ η) :
    ∀ η > 0, ∀ᶠ n in atTop, prb (fun ω => D n ω ≤ δ₀ ^ 2 - z * σh n ω) ≤ α + η := by
  intro η hη
  obtain ⟨ε, hε, hN⟩ := hnorm (η / 2) (half_pos hη)
  have hε₁ : 0 < ε / (z + 1) := div_pos hε (by linarith)
  have hzε : z * (ε / (z + 1)) ≤ ε := by
    rw [mul_div_assoc', div_le_iff₀ (by linarith)]
    nlinarith
  filter_upwards [hN, hcons (ε / (z + 1)) hε₁ (η / 2) (half_pos hη)] with n h1 h2
  calc prb (fun ω => D n ω ≤ δ₀ ^ 2 - z * σh n ω)
      ≤ prb (fun ω => (D n ω - Expect.E (D n)) / σ n ≤ -z + ε)
        + prb (fun ω => ε / (z + 1) < |σh n ω / σ n - 1|) := by
        apply prb_le_add
        intro ω hω
        by_cases hc : ε / (z + 1) < |σh n ω / σ n - 1|
        · exact Or.inr hc
        · left
          have hd : D n ω - Expect.E (D n) ≤ -z * σh n ω := by
            have := equivalence_reject_imp hδ hH0 (hup n) hω
            linarith
          have := standardised_le hz (hσ n) hd (not_lt.mp hc)
          linarith
    _ ≤ (α + η / 2) + η / 2 := add_le_add h1 h2
    _ = α + η := by ring

/-- **Proposition 9, the coverage of the upper confidence bound.** Under the
hypotheses of `equivalence_asymptotic_level`, the probability that
`(D + z σ̂)^{1/2}` falls below `W₂(P, Q)` is at most `α + η` for all large
`n`, for every `η > 0`: the coverage is asymptotically at least `1 - α`. -/
theorem upper_bound_asymptotic_coverage {Ω : ℕ → Type*} [∀ n, Expectation ℝ (Ω n)]
    {W z α : ℝ} (hz : 0 ≤ z)
    (D σh : (n : ℕ) → Ω n → ℝ) (σ : ℕ → ℝ) (hσ : ∀ n, 0 < σ n)
    (hup : ∀ n, W ^ 2 ≤ Expect.E (D n))
    (hnorm : ∀ η > 0, ∃ ε > 0, ∀ᶠ n in atTop,
      prb (fun ω => (D n ω - Expect.E (D n)) / σ n ≤ -z + ε) ≤ α + η)
    (hcons : ∀ ε > 0, ∀ η > 0, ∀ᶠ n in atTop,
      prb (fun ω => ε < |σh n ω / σ n - 1|) ≤ η) :
    ∀ η > 0, ∀ᶠ n in atTop, prb (fun ω => √(D n ω + z * σh n ω) < W) ≤ α + η := by
  intro η hη
  obtain ⟨ε, hε, hN⟩ := hnorm (η / 2) (half_pos hη)
  have hε₁ : 0 < ε / (z + 1) := div_pos hε (by linarith)
  have hzε : z * (ε / (z + 1)) ≤ ε := by
    rw [mul_div_assoc', div_le_iff₀ (by linarith)]
    nlinarith
  filter_upwards [hN, hcons (ε / (z + 1)) hε₁ (η / 2) (half_pos hη)] with n h1 h2
  calc prb (fun ω => √(D n ω + z * σh n ω) < W)
      ≤ prb (fun ω => (D n ω - Expect.E (D n)) / σ n ≤ -z + ε)
        + prb (fun ω => ε / (z + 1) < |σh n ω / σ n - 1|) := by
        apply prb_le_add
        intro ω hω
        by_cases hc : ε / (z + 1) < |σh n ω / σ n - 1|
        · exact Or.inr hc
        · left
          have hW : 0 < W := lt_of_le_of_lt (Real.sqrt_nonneg _) hω
          have hmiss : D n ω + z * σh n ω < W ^ 2 := (Real.sqrt_lt' hW).mp hω
          have hd : D n ω - Expect.E (D n) ≤ -z * σh n ω := by
            have := upper_bound_miss_imp (hup n) hmiss
            linarith
          have := standardised_le hz (hσ n) hd (not_lt.mp hc)
          linarith
    _ ≤ (α + η / 2) + η / 2 := add_le_add h1 h2
    _ = α + η := by ring

/-- `a < b` with `0 ≤ a` gives `a² < b²`. -/
theorem sq_lt_sq_of_lt' {a b : ℝ} (ha : 0 ≤ a) (hab : a < b) : a ^ 2 < b ^ 2 := by
  nlinarith

/-- **Proposition 9 (ii), the debiased test with estimated floors.** Let the
correction `g n` be exact, `E D²_n - g n = W₂²` (on the scalar-affine family
by Corollary 1, `debiased_asymptotic_level_family`), and let `ĝ n` estimate it. Under the
hypotheses of `equivalence_asymptotic_level` and if `(ĝ - g)/σ → 0` in
probability, the test that declares `W₂(P, Q) < δ₀` when
`D² - ĝ ≤ δ₀² - z σ̂` does so with probability at most `α + η` for all large
`n`, for every `η > 0`: it has asymptotic level `α`. -/
theorem debiased_asymptotic_level {Ω : ℕ → Type*} [∀ n, Expectation ℝ (Ω n)]
    {W δ₀ z α : ℝ} (hδ : 0 ≤ δ₀) (hH0 : δ₀ ≤ W) (hz : 0 ≤ z)
    (D σh gh : (n : ℕ) → Ω n → ℝ) (σ g : ℕ → ℝ) (hσ : ∀ n, 0 < σ n)
    (hexact : ∀ n, Expect.E (D n) - g n = W ^ 2)
    (hnorm : ∀ η > 0, ∃ ε > 0, ∀ᶠ n in atTop,
      prb (fun ω => (D n ω - Expect.E (D n)) / σ n ≤ -z + ε) ≤ α + η)
    (hcons : ∀ ε > 0, ∀ η > 0, ∀ᶠ n in atTop,
      prb (fun ω => ε < |σh n ω / σ n - 1|) ≤ η)
    (hfloor : ∀ ε > 0, ∀ η > 0, ∀ᶠ n in atTop,
      prb (fun ω => ε < |(gh n ω - g n) / σ n|) ≤ η) :
    ∀ η > 0, ∀ᶠ n in atTop,
      prb (fun ω => D n ω - gh n ω ≤ δ₀ ^ 2 - z * σh n ω) ≤ α + η := by
  intro η hη
  have hη3 : 0 < η / 3 := by positivity
  obtain ⟨ε, hε, hN⟩ := hnorm (η / 3) hη3
  have hz1 : 0 < 2 * (z + 1) := by linarith
  have hε₁ : 0 < ε / (2 * (z + 1)) := div_pos hε hz1
  have hzε : z * (ε / (2 * (z + 1))) ≤ ε / 2 := by
    rw [mul_div_assoc', div_le_div_iff₀ hz1 (by norm_num : (0 : ℝ) < 2)]
    nlinarith
  filter_upwards [hN, hcons _ hε₁ (η / 3) hη3, hfloor (ε / 2) (half_pos hε) (η / 3) hη3]
    with n h1 h2 h3
  have hW2 : δ₀ ^ 2 ≤ W ^ 2 := pow_le_pow_left₀ hδ hH0 2
  calc prb (fun ω => D n ω - gh n ω ≤ δ₀ ^ 2 - z * σh n ω)
      ≤ prb (fun ω => (D n ω - Expect.E (D n)) / σ n ≤ -z + ε)
        + prb (fun ω => ε / (2 * (z + 1)) < |σh n ω / σ n - 1|
            ∨ ε / 2 < |(gh n ω - g n) / σ n|) := by
        apply prb_le_add
        intro ω hω
        by_cases hc : ε / (2 * (z + 1)) < |σh n ω / σ n - 1|
            ∨ ε / 2 < |(gh n ω - g n) / σ n|
        · exact Or.inr hc
        · left
          push_neg at hc
          obtain ⟨hc1, hc2⟩ := hc
          have hd : D n ω - Expect.E (D n) ≤ -z * σh n ω + (gh n ω - g n) := by
            have := hexact n
            linarith
          have hr1 : 1 - ε / (2 * (z + 1)) ≤ σh n ω / σ n := by
            have := (abs_le.mp hc1).1
            linarith
          have hr1' : σ n * (1 - ε / (2 * (z + 1))) ≤ σh n ω := by
            rw [le_div_iff₀ (hσ n)] at hr1
            linarith
          have hr2 : (gh n ω - g n) / σ n ≤ ε / 2 := le_trans (le_abs_self _) hc2
          have hr2' : gh n ω - g n ≤ ε / 2 * σ n := by
            rw [div_le_iff₀ (hσ n)] at hr2
            exact hr2
          have hk1 := mul_le_mul_of_nonneg_left hr1' hz
          have hk2 := mul_le_mul_of_nonneg_right hzε (hσ n).le
          rw [div_le_iff₀ (hσ n)]
          nlinarith
    _ ≤ (α + η / 3) + (η / 3 + η / 3) := add_le_add h1 (le_trans (prb_le_add (fun _ h => h))
          (add_le_add h2 h3))
    _ = α + η := by ring

/-- **Proposition 9 (ii) on the scalar-affine family.** If `E D²_n = W₂² + λ φ n`
and the floors are `φ n` and `λ² φ n` (Corollary 1), the geometric correction
`g n = (φ n · λ² φ n)^{1/2}` is exact, and the debiased test with estimated
floors `ĝ` has asymptotic level `α` when `(ĝ - g)/σ → 0` in probability. -/
theorem debiased_asymptotic_level_family {Ω : ℕ → Type*} [∀ n, Expectation ℝ (Ω n)]
    {W δ₀ z α l : ℝ} (hl : 0 ≤ l) (hδ : 0 ≤ δ₀)
    (hH0 : δ₀ ≤ W) (hz : 0 ≤ z) (D σh gh : (n : ℕ) → Ω n → ℝ) (σ φ : ℕ → ℝ) (hσ : ∀ n, 0 < σ n)
    (hφ : ∀ n, 0 ≤ φ n) (hmean : ∀ n, Expect.E (D n) = W ^ 2 + l * φ n)
    (hnorm : ∀ η > 0, ∃ ε > 0, ∀ᶠ n in atTop,
      prb (fun ω => (D n ω - Expect.E (D n)) / σ n ≤ -z + ε) ≤ α + η)
    (hcons : ∀ ε > 0, ∀ η > 0, ∀ᶠ n in atTop,
      prb (fun ω => ε < |σh n ω / σ n - 1|) ≤ η)
    (hfloor : ∀ ε > 0, ∀ η > 0, ∀ᶠ n in atTop,
      prb (fun ω => ε < |(gh n ω - √(φ n * (l ^ 2 * φ n))) / σ n|) ≤ η) :
    ∀ η > 0, ∀ᶠ n in atTop,
      prb (fun ω => D n ω - gh n ω ≤ δ₀ ^ 2 - z * σh n ω) ≤ α + η := by
  refine debiased_asymptotic_level hδ hH0 hz D σh gh σ (fun n => √(φ n * (l ^ 2 * φ n))) hσ
    (fun n => ?_) hnorm hcons hfloor
  show Expect.E (D n) - √(φ n * (l ^ 2 * φ n)) = W ^ 2
  rw [hmean n, show φ n * (l ^ 2 * φ n) = (l * φ n) ^ 2 by ring,
    Real.sqrt_sq (mul_nonneg hl (hφ n))]
  ring

/-- **Proposition 9 (ii), the floor error from Lemma 1 (ii).** If the
standard deviation `σ n` of `D²` satisfies `n σ² → s > 0` and the estimated
correction has `n E (ĝ - g)² → 0` (Lemma 1 (ii) for `p ≥ 5`), then
`(ĝ - g)/σ → 0` in probability, the hypothesis `hfloor` above. -/
theorem floor_error_of_L2 {Ω : ℕ → Type*} [∀ n, Expectation ℝ (Ω n)]
    (gh : (n : ℕ) → Ω n → ℝ) (g σ : ℕ → ℝ) {s : ℝ} (hs : 0 < s)
    (hσ : ∀ n, 0 < σ n) (hσlim : Tendsto (fun n : ℕ => (n : ℝ) * σ n ^ 2) atTop (𝓝 s))
    (hL2 : Tendsto (fun n : ℕ => (n : ℝ) * Expect.E (fun ω => (gh n ω - g n) ^ 2)) atTop
      (𝓝 0)) :
    ∀ ε > 0, ∀ η > 0, ∀ᶠ n in atTop, prb (fun ω => ε < |(gh n ω - g n) / σ n|) ≤ η := by
  intro ε hε η hη
  have hq := hL2.div hσlim hs.ne'
  rw [zero_div] at hq
  have hev := hq.eventually (gt_mem_nhds (show (0 : ℝ) < ε ^ 2 * η by positivity))
  filter_upwards [hev, eventually_ge_atTop 1] with n hn hn1
  have hnpos : (0 : ℝ) < n := Nat.cast_pos.mpr hn1
  have hσn := hσ n
  have hn' : n * Expect.E (fun ω => (gh n ω - g n) ^ 2) / (n * σ n ^ 2) < ε ^ 2 * η := hn
  calc prb (fun ω => ε < |(gh n ω - g n) / σ n|)
      ≤ Expect.E (fun ω => (1 / (ε ^ 2 * σ n ^ 2)) * (gh n ω - g n) ^ 2) := by
        apply prb_le_E
        · intro ω
          positivity
        · intro ω hω
          have h1 : ε ^ 2 < ((gh n ω - g n) / σ n) ^ 2 := by
            have := sq_lt_sq_of_lt' hε.le hω
            rwa [sq_abs] at this
          rw [div_pow, lt_div_iff₀ (by positivity)] at h1
          rw [one_div_mul_eq_div, le_div_iff₀ (by positivity), one_mul]
          linarith
    _ = (n * Expect.E (fun ω => (gh n ω - g n) ^ 2) / (n * σ n ^ 2)) / ε ^ 2 := by
        rw [E_mul_left]
        field_simp
        ring
    _ ≤ η := by
        rw [div_le_iff₀ (by positivity)]
        linarith

end Prob

end Bracket
end CertgenBridge
