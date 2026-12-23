import BridgeEmpirical
import BridgeFamily
import BridgeDesign

/-!
# Samples of unequal sizes (Theorem 2)

For `n` real and `m` generated rows the plug-in distance is
`D²(X, Y) = W₂²(μ_n, ν_m)`, the infimum of the transport cost over the
couplings of two empirical laws of different sizes (`D2u`). It equals the
assignment value `Bracket.D2` when `m = n` (`D2u_eq_D2`), and for `m = K n`
it is the assignment problem on the real rows repeated `K` times
(`D2u_repeat`).

* **Theorem 2 (i)** (`w2sq_aff`, `unequal_family`): a coupling of `P` and `Q`
  and its image under `id ⊗ T` have costs related by the affine map of
  Proposition 2, so the infima are; the expectations and the two unbiased
  corrections follow as in Corollary 1.
* **Theorem 2 (ii)** (`w2sq_le_E`, `D2u_succ_le`, `E_D2u_succ_le`,
  `w2sq_le_E_D2u`, `E_D2u_tendsto`): `W₂²` is jointly convex, an empirical
  law of `m + 1` points is the mean of its `m + 1` leave-one-out laws, and
  the limit in `m` is Minkowski's inequality with the triangle inequality of
  `W₂` (a hypothesis here, as in Proposition 5) and the convergence of
  `E W₂²(ν_m, Q)` to zero.
* **Theorem 2 (iii)** (`linear_part_variance_unequal`, `sd_tendsto_unequal`,
  `saving_eq`, `rows_ratio_tendsto`): the variance of the linear part, the
  limit of the scaled standard deviation with a remainder `o(n^{-1/2})` in
  `L²` (the theorem of del Barrio and Loubes, cited), and the saving `S(K)`
  in real rows. The limit in law is `Design.slutsky`, which does not involve
  the sizes.
-/

open Finset

namespace CertgenBridge
namespace Unequal

open Certgen CertgenBridge.Expect CertgenBridge.Assignment CertgenBridge.Bracket
open CertgenBridge.Empirical CertgenBridge.Family

/-! ## Product and mixture of laws -/

section Laws

variable {S : Type*}

/-- The law of two independent draws, as an iterated expectation. -/
noncomputable def prodLaw (P Q : Law S) : Law (S × S) where
  E h := P.E (fun a => Q.E (fun b => h (a, b)))
  mono hfg := P.mono (fun a => Q.mono (fun b => hfg (a, b)))
  add := by
    intro f g
    show P.E (fun a => Q.E (fun b => f (a, b) + g (a, b))) = _
    rw [show (fun a => Q.E (fun b => f (a, b) + g (a, b)))
      = fun a => Q.E (fun b => f (a, b)) + Q.E (fun b => g (a, b)) from
        funext (fun a => Q.add)]
    exact P.add
  const c := by
    show P.E (fun _ => Q.E (fun _ => c)) = c
    rw [show (fun _ : S => Q.E (fun _ => c)) = fun _ => c from funext (fun _ => Q.const c)]
    exact P.const c
  smul c f := by
    show P.E (fun a => Q.E (fun b => c * f (a, b))) = _
    rw [show (fun a => Q.E (fun b => c * f (a, b))) = fun a => c * Q.E (fun b => f (a, b)) from
      funext (fun a => Q.smul c (fun b => f (a, b)))]
    exact P.smul c _

/-- Two laws always have a coupling. -/
theorem prodLaw_isCoupling (P Q : Law S) : IsCoupling (prodLaw P Q) P Q :=
  ⟨fun f => congrArg P.E (funext (fun a => Q.const (f a))), fun f => P.const (Q.E f)⟩

/-- The mixture of a family of laws over a random index. -/
noncomputable def mixLaw {Ω T : Type*} [Expectation ℝ Ω] (π : Ω → Law T) : Law T where
  E h := Expect.E (fun ω => (π ω).E h)
  mono hfg := E_mono (fun ω => (π ω).mono hfg)
  add := by
    intro f g
    rw [← E_add]
    exact E_congr (fun ω => (π ω).add)
  const c := by
    show Expect.E (fun ω => (π ω).E (fun _ => c)) = c
    rw [E_congr (fun ω => (π ω).const c), E_const]
  smul c f := by
    rw [← E_mul_left]
    exact E_congr (fun ω => (π ω).smul c f)

end Laws

section Metric

variable {S : Type*} [NormedAddCommGroup S]

/-- A coupling whose cost is within `ε` of the infimum. -/
theorem exists_tcost_lt (P Q : Law S) {ε : ℝ} (hε : 0 < ε) :
    ∃ π, IsCoupling π P Q ∧ tcost π < w2sq P Q + ε := by
  have hne : (tcost '' {π | IsCoupling π P Q}).Nonempty :=
    ⟨_, prodLaw P Q, prodLaw_isCoupling P Q, rfl⟩
  obtain ⟨_, ⟨π, hπ, rfl⟩, h⟩ := exists_lt_of_csInf_lt hne (lt_add_of_pos_right (w2sq P Q) hε)
  exact ⟨π, hπ, h⟩

/-- `W₂²` of any two laws is non-negative. -/
theorem w2sq_nonneg' (P Q : Law S) : 0 ≤ w2sq P Q :=
  w2sq_nonneg P Q ⟨_, prodLaw_isCoupling P Q⟩

/-- **Joint convexity of `W₂²`**: if `P` and `Q` are the mixtures of the laws
`P_ω` and `Q_ω`, then `W₂²(P, Q) ≤ E W₂²(P_ω, Q_ω)`. -/
theorem w2sq_le_E {Ω : Type*} [Expectation ℝ Ω] {P Q : Law S} (P' Q' : Ω → Law S)
    (hP : ∀ f, Expect.E (fun ω => (P' ω).E f) = P.E f)
    (hQ : ∀ f, Expect.E (fun ω => (Q' ω).E f) = Q.E f) :
    w2sq P Q ≤ Expect.E (fun ω => w2sq (P' ω) (Q' ω)) := by
  refine le_of_forall_pos_le_add (fun ε hε => ?_)
  choose π hπ hc using fun ω => exists_tcost_lt (P' ω) (Q' ω) hε
  have hcoup : IsCoupling (mixLaw π) P Q :=
    ⟨fun f => (E_congr (fun ω => (hπ ω).1 f)).trans (hP f),
      fun f => (E_congr (fun ω => (hπ ω).2 f)).trans (hQ f)⟩
  calc w2sq P Q ≤ tcost (mixLaw π) := w2sq_le_tcost hcoup
    _ = Expect.E (fun ω => tcost (π ω)) := rfl
    _ ≤ Expect.E (fun ω => w2sq (P' ω) (Q' ω) + ε) := E_mono (fun ω => (hc ω).le)
    _ = Expect.E (fun ω => w2sq (P' ω) (Q' ω)) + ε := by rw [E_add, E_const]

/-! ## The plug-in distance between samples of two sizes -/

/-- The squared plug-in distance `D²_{n,m} = W₂²(μ_n, ν_m)`. -/
noncomputable def D2u {n m : ℕ} (hn : 0 < n) (hm : 0 < m) (x : Fin n → S) (y : Fin m → S) : ℝ :=
  w2sq (emp hn x) (emp hm y)

/-- For equal sizes it is the assignment value of the other sections. -/
theorem D2u_eq_D2 {n : ℕ} (hn : 0 < n) (x y : Fin n → S) : D2u hn hn x y = D2 x y :=
  w2sq_emp_eq_D2 hn x y

theorem D2u_nonneg {n m : ℕ} (hn : 0 < n) (hm : 0 < m) (x : Fin n → S) (y : Fin m → S) :
    0 ≤ D2u hn hm x y :=
  w2sq_nonneg' _ _

theorem D2u_comm {n m : ℕ} (hn : 0 < n) (hm : 0 < m) (x : Fin n → S) (y : Fin m → S) :
    D2u hn hm x y = D2u hm hn y x :=
  w2sq_comm _ _

/-- For `m = K n` the distance is an assignment problem on the real rows
repeated `K` times. -/
theorem D2u_repeat {n K : ℕ} (hn : 0 < n) (hK : 0 < K) (x : Fin n → S) (y : Fin (K * n) → S) :
    D2u hn (Nat.mul_pos hK hn) x y
      = D2 (fun i => x (finProdFinEquiv.symm i).2) y := by
  rw [← w2sq_emp_eq_D2 (Nat.mul_pos hK hn)]
  have h : emp hn x = emp (Nat.mul_pos hK hn) (fun i => x (finProdFinEquiv.symm i).2) := by
    have hE : ∀ f : S → ℝ, (∑ i, f (x i)) / (n : ℝ)
        = (∑ i : Fin (K * n), f (x (finProdFinEquiv.symm i).2)) / ((K * n : ℕ) : ℝ) := by
      intro f
      rw [Equiv.sum_comp finProdFinEquiv.symm (fun q : Fin K × Fin n => f (x q.2)),
        Fintype.sum_prod_type]
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      have h1 : (K : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hK.ne'
      have h2 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
      push_cast
      field_simp
      ring
    unfold emp
    congr 1
    exact funext hE
  unfold D2u
  rw [h]

/-! ## Theorem 2 (ii): the bias falls with the generated sample -/

omit [NormedAddCommGroup S] in
/-- An empirical law of `m + 1` points is the mean of its leave-one-out laws. -/
theorem mean_leave_one_out {m : ℕ} (hm : 0 < m) (y : Fin (m + 1) → S) (f : S → ℝ) :
    (∑ j : Fin (m + 1), (emp hm (y ∘ j.succAbove)).E f) / ((m + 1 : ℕ) : ℝ)
      = (emp (Nat.succ_pos m) y).E f := by
  show (∑ j : Fin (m + 1), (∑ k, f (y (j.succAbove k))) / (m : ℝ)) / ((m + 1 : ℕ) : ℝ)
    = (∑ i, f (y i)) / ((m + 1 : ℕ) : ℝ)
  have h : ∀ j : Fin (m + 1), ∑ k, f (y (j.succAbove k)) = ∑ i, f (y i) - f (y j) := by
    intro j
    rw [Fin.sum_univ_succAbove (fun i => f (y i)) j]
    ring
  have hm' : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
  congr 1
  rw [← Finset.sum_div, Finset.sum_congr rfl (fun j _ => h j), Finset.sum_sub_distrib,
    Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  push_cast
  field_simp
  ring

/-- **Theorem 2 (ii)**, for the samples: the distance to `m + 1` points is at
most the mean of the distances to `m` of them. -/
theorem D2u_succ_le {n m : ℕ} (hn : 0 < n) (hm : 0 < m) (x : Fin n → S) (y : Fin (m + 1) → S) :
    D2u hn (Nat.succ_pos m) x y
      ≤ (∑ j : Fin (m + 1), D2u hn hm x (y ∘ j.succAbove)) / ((m + 1 : ℕ) : ℝ) := by
  letI : Expectation ℝ (Fin (m + 1)) := emp (Nat.succ_pos m) id
  exact w2sq_le_E (Ω := Fin (m + 1)) (fun _ => emp hn x) (fun j => emp hm (y ∘ j.succAbove))
    (fun f => E_const _) (fun f => mean_leave_one_out hm y f)

section Prob

variable {Ω : Type*} [Expectation ℝ Ω]

/-- **Theorem 2 (ii), the second inequality**: `E D²_{n,m+1} ≤ E D²_{n,m}`,
with `d` the common value of the expectation over any `m` of the `m + 1`
rows. -/
theorem E_D2u_succ_le {n m : ℕ} (hn : 0 < n) (hm : 0 < m) (X : Ω → Fin n → S)
    (Y : Ω → Fin (m + 1) → S) {d : ℝ}
    (hd : ∀ j : Fin (m + 1), Expect.E (fun ω => D2u hn hm (X ω) (Y ω ∘ j.succAbove)) = d) :
    Expect.E (fun ω => D2u hn (Nat.succ_pos m) (X ω) (Y ω)) ≤ d := by
  have hm1 : ((m + 1 : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.succ_ne_zero m)
  refine (E_mono (fun ω => D2u_succ_le hn hm (X ω) (Y ω))).trans (le_of_eq ?_)
  rw [E_congr (fun ω => div_eq_mul_inv _ _), E_mul_right, E_sum,
    Finset.sum_congr rfl (fun j _ => hd j), Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul]
  field_simp

/-- **Theorem 2 (ii), the first inequality**: `W₂²(P, Q) ≤ E D²_{n,m}`. -/
theorem w2sq_le_E_D2u {n m : ℕ} (hn : 0 < n) (hm : 0 < m) {X : Ω → Fin n → S}
    {Y : Ω → Fin m → S} {P Q : Law S} (hX : ExpectedEmpirical hn X P)
    (hY : ExpectedEmpirical hm Y Q) :
    w2sq P Q ≤ Expect.E (fun ω => D2u hn hm (X ω) (Y ω)) :=
  w2sq_le_E (fun ω => emp hn (X ω)) (fun ω => emp hm (Y ω)) hX hY

open Filter Topology in
/-- The mean squares of two sequences whose difference tends to zero in `L²`
have the same limit. -/
theorem E_sq_tendsto {D c : ℕ → Ω → ℝ} {a : Ω → ℝ} (hD : ∀ m ω, 0 ≤ D m ω) (ha : ∀ ω, 0 ≤ a ω)
    (h1 : ∀ m ω, D m ω ≤ a ω + c m ω) (h2 : ∀ m ω, a ω ≤ D m ω + c m ω)
    (hc : Tendsto (fun m => Expect.E (fun ω => c m ω ^ 2)) atTop (𝓝 0)) :
    Tendsto (fun m => Expect.E (fun ω => D m ω ^ 2)) atTop (𝓝 (Expect.E (fun ω => a ω ^ 2))) := by
  have hs : Tendsto (fun m => √(Expect.E (fun ω => c m ω ^ 2))) atTop (𝓝 0) := by
    have := (Real.continuous_sqrt.tendsto 0).comp hc
    rwa [Real.sqrt_zero] at this
  have key : Tendsto (fun m => √(Expect.E (fun ω => D m ω ^ 2))) atTop
      (𝓝 √(Expect.E (fun ω => a ω ^ 2))) := by
    rw [tendsto_iff_norm_sub_tendsto_zero]
    refine squeeze_zero (fun m => norm_nonneg _) (fun m => ?_) hs
    have u1 : √(Expect.E (fun ω => D m ω ^ 2))
        ≤ √(Expect.E (fun ω => a ω ^ 2)) + √(Expect.E (fun ω => c m ω ^ 2)) :=
      (Real.sqrt_le_sqrt (E_mono (fun ω => pow_le_pow_left₀ (hD m ω) (h1 m ω) 2))).trans
        (sqrt_E_add_sq_le a (c m))
    have u2 : √(Expect.E (fun ω => a ω ^ 2))
        ≤ √(Expect.E (fun ω => D m ω ^ 2)) + √(Expect.E (fun ω => c m ω ^ 2)) :=
      (Real.sqrt_le_sqrt (E_mono (fun ω => pow_le_pow_left₀ (ha ω) (h2 m ω) 2))).trans
        (sqrt_E_add_sq_le (D m) (c m))
    rw [Real.norm_eq_abs, abs_le]
    constructor <;> linarith
  have h := key.pow 2
  rw [Real.sq_sqrt (E_nonneg (fun ω => sq_nonneg _))] at h
  exact h.congr (fun m => Real.sq_sqrt (E_nonneg (fun ω => sq_nonneg _)))

open Filter Topology in
/-- **Theorem 2 (ii), the limit**: `E D²_{n,m} → E W₂²(μ_n, Q)` as `m → ∞`,
from the triangle inequality of `W₂` between the three laws and
`E W₂²(ν_m, Q) → 0`. -/
theorem E_D2u_tendsto {n : ℕ} (hn : 0 < n) (X : Ω → Fin n → S) (Y : (m : ℕ) → Ω → Fin (m + 1) → S)
    (Q : Law S)
    (h1 : ∀ m ω, √(D2u hn (Nat.succ_pos m) (X ω) (Y m ω))
      ≤ √(w2sq (emp hn (X ω)) Q) + √(w2sq Q (emp (Nat.succ_pos m) (Y m ω))))
    (h2 : ∀ m ω, √(w2sq (emp hn (X ω)) Q)
      ≤ √(D2u hn (Nat.succ_pos m) (X ω) (Y m ω)) + √(w2sq Q (emp (Nat.succ_pos m) (Y m ω))))
    (hQ : Tendsto (fun m => Expect.E (fun ω => w2sq Q (emp (Nat.succ_pos m) (Y m ω)))) atTop
      (𝓝 0)) :
    Tendsto (fun m => Expect.E (fun ω => D2u hn (Nat.succ_pos m) (X ω) (Y m ω))) atTop
      (𝓝 (Expect.E (fun ω => w2sq (emp hn (X ω)) Q))) := by
  have h := E_sq_tendsto (fun m ω => Real.sqrt_nonneg _) (fun ω => Real.sqrt_nonneg _) h1 h2
    (hQ.congr (fun m => E_congr (fun ω => (Real.sq_sqrt (w2sq_nonneg' _ _)).symm)))
  rw [E_congr (fun ω => Real.sq_sqrt (w2sq_nonneg' _ _))] at h
  exact h.congr (fun m => E_congr (fun ω => Real.sq_sqrt (D2u_nonneg hn _ _ _)))

end Prob

/-- If the couplings of two pairs of laws correspond and their costs are
related by `c ↦ l c + K` with `l > 0`, so are the values of `W₂²`. -/
theorem w2sq_transform {P Q P' Q' : Law S} {l K : ℝ} (hl : 0 < l)
    (fwd : ∀ π, IsCoupling π P Q → ∃ π', IsCoupling π' P' Q' ∧ tcost π' = l * tcost π + K)
    (bwd : ∀ π', IsCoupling π' P' Q' → ∃ π, IsCoupling π P Q ∧ tcost π' = l * tcost π + K) :
    w2sq P' Q' = l * w2sq P Q + K := by
  apply le_antisymm
  · have h : (w2sq P' Q' - K) / l ≤ w2sq P Q := by
      refine le_w2sq ⟨_, prodLaw_isCoupling P Q⟩ (fun π hπ => ?_)
      obtain ⟨π', h', e⟩ := fwd π hπ
      rw [div_le_iff₀ hl]
      linarith [w2sq_le_tcost h']
    rw [div_le_iff₀ hl] at h
    linarith
  · refine le_w2sq ⟨_, prodLaw_isCoupling P' Q'⟩ (fun π' h' => ?_)
    obtain ⟨π, h, e⟩ := bwd π' h'
    rw [e]
    linarith [mul_le_mul_of_nonneg_left (w2sq_le_tcost h) hl.le]

end Metric

/-! ## Theorem 2 (i): the scalar-affine family -/

section Affine

variable {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- The inverse of `aff c v l` for `l ≠ 0`. -/
noncomputable def affInv (c v : F) (l : ℝ) (b : F) : F := c + l⁻¹ • (b - (c + v))

theorem aff_affInv (c v : F) {l : ℝ} (hl : l ≠ 0) (b : F) : aff c v l (affInv c v l b) = b := by
  unfold aff affInv
  rw [add_sub_cancel_left, smul_smul, mul_inv_cancel₀ hl, one_smul]
  abel

theorem affInv_aff (c v : F) {l : ℝ} (hl : l ≠ 0) (y : F) : affInv c v l (aff c v l y) = y := by
  unfold aff affInv
  rw [add_sub_cancel_left, smul_smul, inv_mul_cancel₀ hl, one_smul]
  abel

omit [NormedAddCommGroup F] [InnerProductSpace ℝ F] in
/-- The image of a coupling under a pair of maps is a coupling of the images. -/
theorem image_isCoupling (g h : F → F) {P Q : Law F} {π : Law (F × F)} (hπ : IsCoupling π P Q) :
    IsCoupling (image (Prod.map g h) π) (push g P) (push h Q) :=
  ⟨fun f => hπ.1 (fun a => f (g a)), fun f => hπ.2 (fun b => f (h b))⟩

omit [NormedAddCommGroup F] [InnerProductSpace ℝ F] in
theorem push_push_of_leftInverse {g h : F → F} (hgh : ∀ a, h (g a) = a) (P : Law F) (f : F → ℝ) :
    (push h (push g P)).E f = P.E f :=
  law_congr P (fun a => congrArg f (hgh a))

/-- **Theorem 2 (i), the identity for laws**: for `T y = c + v + l (y - c)`
with `l > 0`, `W₂²(P, T#Q) = l W₂²(P, Q) + E_P b + E_Q c`, where `b` and `c`
are the parts of the transformed cost that do not depend on the coupling. -/
theorem w2sq_aff (P Q : Law F) (c v : F) {l : ℝ} (hl : 0 < l) :
    w2sq P (push (aff c v l) Q) = l * w2sq P Q + (P.E (bx c v l) + Q.E (cy c v l)) := by
  have hcost : ∀ π, IsCoupling π P Q →
      tcost (image (Prod.map id (aff c v l)) π)
        = l * tcost π + (P.E (bx c v l) + Q.E (cy c v l)) := by
    intro π hπ
    show π.E (fun z => ‖z.1 - aff c v l z.2‖ ^ 2) = _
    rw [law_congr π (fun z => sq_aff c v l z.1 z.2), π.add, π.smul, π.add, hπ.1, hπ.2]
    rfl
  refine w2sq_transform hl (fun π hπ => ⟨_, image_isCoupling id (aff c v l) hπ, hcost π hπ⟩)
    (fun π' h' => ?_)
  have h1 := image_isCoupling id (affInv c v l) h'
  have h2 : IsCoupling (image (Prod.map id (affInv c v l)) π') P Q :=
    ⟨h1.1, fun f => (h1.2 f).trans (push_push_of_leftInverse (affInv_aff c v hl.ne') Q f)⟩
  refine ⟨_, h2, ?_⟩
  rw [← hcost _ h2]
  show π'.E (fun z => ‖z.1 - z.2‖ ^ 2)
    = π'.E (fun z => ‖z.1 - aff c v l (affInv c v l z.2)‖ ^ 2)
  exact law_congr π' (fun z => by rw [aff_affInv c v hl.ne'])

/-- Both laws transformed: `W₂²(T#P, T#Q) = l² W₂²(P, Q)`. -/
theorem w2sq_aff_both (P Q : Law F) (c v : F) {l : ℝ} (hl : 0 < l) :
    w2sq (push (aff c v l) P) (push (aff c v l) Q) = l ^ 2 * w2sq P Q := by
  have hcost : ∀ π : Law (F × F),
      tcost (image (Prod.map (aff c v l) (aff c v l)) π) = l ^ 2 * tcost π + 0 := by
    intro π
    show π.E (fun z => ‖aff c v l z.1 - aff c v l z.2‖ ^ 2) = _
    rw [law_congr π (g := fun z => l ^ 2 * ‖z.1 - z.2‖ ^ 2) (fun z => by
      rw [aff_sub_aff, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]), π.smul, add_zero]
    rfl
  rw [← add_zero (l ^ 2 * w2sq P Q)]
  refine w2sq_transform (by positivity)
    (fun π hπ => ⟨_, image_isCoupling _ _ hπ, hcost π⟩) (fun π' h' => ?_)
  have h1 := image_isCoupling (affInv c v l) (affInv c v l) h'
  refine ⟨image (Prod.map (affInv c v l) (affInv c v l)) π',
    ⟨fun f => (h1.1 f).trans (push_push_of_leftInverse (affInv_aff c v hl.ne') P f),
      fun f => (h1.2 f).trans (push_push_of_leftInverse (affInv_aff c v hl.ne') Q f)⟩, ?_⟩
  rw [← hcost]
  show π'.E (fun z => ‖z.1 - z.2‖ ^ 2) = π'.E (fun z =>
    ‖aff c v l (affInv c v l z.1) - aff c v l (affInv c v l z.2)‖ ^ 2)
  exact law_congr π' (fun z => by rw [aff_affInv c v hl.ne', aff_affInv c v hl.ne'])

variable {Ω : Type*} [Expectation ℝ Ω]

/-- The expected distance after the transformation, for any two sizes. -/
theorem E_D2u_family {n m : ℕ} (hn : 0 < n) (hm : 0 < m) (X : Ω → Fin n → F) (Y : Ω → Fin m → F)
    {c : F} {τ2 : ℝ}
    (hXm : ∀ i, HasMean (fun ω => X ω i) c) (hYm : ∀ j, HasMean (fun ω => Y ω j) c)
    (hXs : ∀ i, spread (fun ω => X ω i) c = τ2) (hYs : ∀ j, spread (fun ω => Y ω j) c = τ2)
    (v : F) {l : ℝ} (hl : 0 < l) :
    Expect.E (fun ω => D2u hn hm (X ω) (fun j => aff c v l (Y ω j)))
      = l * Expect.E (fun ω => D2u hn hm (X ω) (Y ω)) + (‖v‖ ^ 2 + (1 - l) ^ 2 * τ2) := by
  have hnr : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have hmr : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
  have hpt : ∀ ω, D2u hn hm (X ω) (fun j => aff c v l (Y ω j))
      = l * D2u hn hm (X ω) (Y ω)
        + ((∑ i, bx c v l (X ω i)) * (n : ℝ)⁻¹ + (∑ j, cy c v l (Y ω j)) * (m : ℝ)⁻¹) :=
    fun ω => w2sq_aff (emp hn (X ω)) (emp hm (Y ω)) c v hl
  have hbx : ∀ i, Expect.E (fun ω => bx c v l (X ω i)) = (1 - l) * τ2 + ‖v‖ ^ 2 := by
    intro i
    unfold bx
    have : ∀ ω, (1 - l) * ‖X ω i - c‖ ^ 2 + ‖v‖ ^ 2 - 2 * inner v (X ω i - c)
        = (1 - l) * ‖X ω i - c‖ ^ 2 + (‖v‖ ^ 2 + (-2) * (inner v (X ω i - c) : ℝ)) :=
      fun ω => by ring
    rw [E_congr this, E_add, E_add, E_mul_left, E_mul_left, E_const]
    have h1 : Expect.E (fun ω => ‖X ω i - c‖ ^ 2) = τ2 := hXs i
    have h2 : Expect.E (fun ω => (inner v (X ω i - c) : ℝ)) = 0 := hXm i v
    rw [h1, h2]
    ring
  have hcy : ∀ j, Expect.E (fun ω => cy c v l (Y ω j)) = l * (l - 1) * τ2 := by
    intro j
    unfold cy
    rw [E_add, E_mul_left, E_mul_left]
    have h1 : Expect.E (fun ω => ‖Y ω j - c‖ ^ 2) = τ2 := hYs j
    have h2 : Expect.E (fun ω => (inner v (Y ω j - c) : ℝ)) = 0 := hYm j v
    rw [h1, h2]
    ring
  rw [E_congr hpt, E_add, E_mul_left, E_add, E_mul_right, E_mul_right, E_sum, E_sum]
  simp only [hbx, hcy, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp
  ring

/-- **Theorem 2 (i)**. Let every point of `X` (`n` rows) and of `Y` (`m` rows)
have the law `P`, with mean `c` and spread `τ² > 0`, let
`T y = c + v + λ (y - c)` with `λ > 0`, so that `T Y` is a sample of
`Q = T#P`, and write `φ_P`, `φ_Q` for the floors at the sizes `(n, m)`. Then
`E D²_{n,m} = W₂²(P, Q) + λ φ_P`, `φ_Q = λ² φ_P`, and both
`D² - (φ_P φ_Q)^{1/2}` and `D² - (τ_P / τ_Q) φ_Q` have expectation
`W₂²(P, Q)`. -/
theorem unequal_family {n m : ℕ} (hn : 0 < n) (hm : 0 < m) (P : Law F) {c : F}
    (hc : ∀ w : F, P.E (fun y => inner w (y - c)) = 0) {X : Ω → Fin n → F} {Y : Ω → Fin m → F}
    (hX : ∀ i (f : F → ℝ), Expect.E (fun ω => f (X ω i)) = P.E f)
    (hY : ∀ j (f : F → ℝ), Expect.E (fun ω => f (Y ω j)) = P.E f)
    {τP τQ φP φQ : ℝ} (hτ : 0 < τP) (hτP : P.E (fun y => ‖y - c‖ ^ 2) = τP ^ 2)
    (v : F) {l : ℝ} (hl : 0 < l) (hτQ : τQ = l * τP)
    (hφP : Expect.E (fun ω => D2u hn hm (X ω) (Y ω)) = φP)
    (hφQ : Expect.E (fun ω => D2u hn hm (fun i => aff c v l (X ω i)) (fun j => aff c v l (Y ω j)))
      = φQ) :
    Expect.E (fun ω => D2u hn hm (X ω) (fun j => aff c v l (Y ω j)))
        = w2sq P (push (aff c v l) P) + l * φP ∧
      φQ = l ^ 2 * φP ∧
      Expect.E (fun ω => D2u hn hm (X ω) (fun j => aff c v l (Y ω j)) - √(φP * φQ))
        = w2sq P (push (aff c v l) P) ∧
      Expect.E (fun ω => D2u hn hm (X ω) (fun j => aff c v l (Y ω j)) - τP / τQ * φQ)
        = w2sq P (push (aff c v l) P) := by
  have h1 : Expect.E (fun ω => D2u hn hm (X ω) (fun j => aff c v l (Y ω j)))
      = w2sq P (push (aff c v l) P) + l * φP := by
    rw [E_D2u_family hn hm X Y (fun i w => (hX i _).trans (hc w)) (fun j w => (hY j _).trans (hc w))
      (fun i => (hX i _).trans hτP) (fun j => (hY j _).trans hτP) v hl, hφP,
      w2sq_family P hc v hl.le, hτP]
    ring
  have h2 : φQ = l ^ 2 * φP := by
    rw [← hφQ, ← hφP, ← E_mul_left]
    exact E_congr (fun ω => w2sq_aff_both (emp hn (X ω)) (emp hm (Y ω)) c v hl)
  have h0 : 0 ≤ φP := by
    rw [← hφP]
    exact E_nonneg (fun ω => D2u_nonneg hn hm _ _)
  refine ⟨h1, h2, ?_, ?_⟩
  · rw [E_sub, E_const, h1, h2]
    exact geometric_correction hl.le h0
  · rw [E_sub, E_const, h1, h2, hτQ]
    field_simp
    ring

end Affine

/-! ## Theorem 2 (iii): the variance and the saving in real rows -/

section Variance

variable {Ω : Type*} [Expectation ℝ Ω]

/-- **Theorem 2 (iii), the variance of the linear part.** For centred terms
`ξ`, one for each of the `n` reference rows and of the `m` rows of each
generator, pairwise orthogonal, with second moments `σ_X²`, `σ_A²`, `σ_B²`,
the linear part `n⁻¹ Σ ξ_X + m⁻¹ (Σ ξ_A - Σ ξ_B)` has second moment
`σ_X² / n + (σ_A² + σ_B²) / m`. -/
theorem linear_part_variance_unequal {n m : ℕ} (hn : 0 < n) (hm : 0 < m)
    (ξ : Fin n ⊕ (Fin m ⊕ Fin m) → Ω → ℝ) {vX vA vB : ℝ}
    (horth : ∀ s t, s ≠ t → Expect.E (fun ω => ξ s ω * ξ t ω) = 0)
    (hX : ∀ i, Expect.E (fun ω => ξ (Sum.inl i) ω ^ 2) = vX)
    (hA : ∀ j, Expect.E (fun ω => ξ (Sum.inr (Sum.inl j)) ω ^ 2) = vA)
    (hB : ∀ j, Expect.E (fun ω => ξ (Sum.inr (Sum.inr j)) ω ^ 2) = vB) :
    Expect.E (fun ω => ((∑ i, ξ (Sum.inl i) ω) / n
      + ((∑ j, ξ (Sum.inr (Sum.inl j)) ω) - ∑ j, ξ (Sum.inr (Sum.inr j)) ω) / m) ^ 2)
      = vX / n + (vA + vB) / m := by
  classical
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have hm' : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hm.ne'
  set w : Fin n ⊕ (Fin m ⊕ Fin m) → ℝ :=
    Sum.elim (fun _ => (n : ℝ)⁻¹) (Sum.elim (fun _ => (m : ℝ)⁻¹) (fun _ => -(m : ℝ)⁻¹)) with hw
  have hpt : ∀ ω, ((∑ i, ξ (Sum.inl i) ω) / n
      + ((∑ j, ξ (Sum.inr (Sum.inl j)) ω) - ∑ j, ξ (Sum.inr (Sum.inr j)) ω) / m) ^ 2
      = (∑ s, w s * ξ s ω) ^ 2 := by
    intro ω
    congr 1
    rw [Fintype.sum_sum_type, Fintype.sum_sum_type]
    simp only [hw, Sum.elim_inl, Sum.elim_inr, ← Finset.mul_sum]
    ring
  have ho : ∀ s t, s ≠ t → Expect.E (fun ω => w s * ξ s ω * (w t * ξ t ω)) = 0 := by
    intro s t hst
    rw [E_congr (g := fun ω => w s * w t * (ξ s ω * ξ t ω)) (fun ω => by ring), E_mul_left,
      horth s t hst, mul_zero]
  have hs : ∀ s, Expect.E (fun ω => (w s * ξ s ω) ^ 2) = w s ^ 2 * Expect.E (fun ω => ξ s ω ^ 2) := by
    intro s
    rw [← E_mul_left]
    exact E_congr (fun ω => by ring)
  rw [E_congr hpt, E_sq_sum_orth (fun s ω => w s * ξ s ω) ho,
    Finset.sum_congr rfl (fun s _ => hs s), Fintype.sum_sum_type, Fintype.sum_sum_type]
  simp only [hX, hA, hB, hw, Sum.elim_inl, Sum.elim_inr, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul]
  field_simp
  ring

/-- `σ_AB²(K)`: the reference part, and the generated part over `K`. -/
noncomputable def sigmaSq (vX vG K : ℝ) : ℝ := vX + vG / K

/-- With `m = K n` rows of each generator, `n` times the variance of the
linear part is `σ_AB²(K)`. -/
theorem linear_part_variance_mul {n K : ℕ} (hn : 0 < n) (hK : 0 < K)
    (ξ : Fin n ⊕ (Fin (K * n) ⊕ Fin (K * n)) → Ω → ℝ) {vX vA vB : ℝ}
    (horth : ∀ s t, s ≠ t → Expect.E (fun ω => ξ s ω * ξ t ω) = 0)
    (hX : ∀ i, Expect.E (fun ω => ξ (Sum.inl i) ω ^ 2) = vX)
    (hA : ∀ j, Expect.E (fun ω => ξ (Sum.inr (Sum.inl j)) ω ^ 2) = vA)
    (hB : ∀ j, Expect.E (fun ω => ξ (Sum.inr (Sum.inr j)) ω ^ 2) = vB) :
    (n : ℝ) * Expect.E (fun ω => ((∑ i, ξ (Sum.inl i) ω) / n
      + ((∑ j, ξ (Sum.inr (Sum.inl j)) ω) - ∑ j, ξ (Sum.inr (Sum.inr j)) ω) / (K * n : ℕ)) ^ 2)
      = sigmaSq vX (vA + vB) K := by
  rw [linear_part_variance_unequal hn (Nat.mul_pos hK hn) ξ horth hX hA hB]
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have hK' : (K : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hK.ne'
  unfold sigmaSq
  push_cast
  field_simp
  ring

open Filter Topology in
/-- **Theorem 2 (iii), the standard deviation**: `n^{1/2} sd(Δ̃) → σ_AB(K)`
when the centred difference is a linear part `L n` of variance `σ_AB²(K) / n`
and a remainder that is `o(n^{-1/2})` in `L²`. -/
theorem sd_tendsto_unequal {vX vG K : ℝ} (hX : 0 ≤ vX) (hG : 0 ≤ vG) (hK : 0 < K)
    (L R : ℕ → Ω → ℝ)
    (hL : ∀ᶠ n : ℕ in atTop, (n : ℝ) * Expect.E (fun ω => L n ω ^ 2) = sigmaSq vX vG K)
    (hR : Tendsto (fun n : ℕ => (n : ℝ) * Expect.E (fun ω => R n ω ^ 2)) atTop (𝓝 0)) :
    Tendsto (fun n : ℕ => √(n : ℝ) * √(Expect.E (fun ω => (L n ω + R n ω) ^ 2))) atTop
      (𝓝 √(sigmaSq vX vG K)) := by
  have h0 : 0 ≤ sigmaSq vX vG K := add_nonneg hX (div_nonneg hG hK.le)
  refine Design.rms_tendsto (Real.sqrt_nonneg _) L R ?_ hR
  filter_upwards [hL] with n hn
  rw [hn, Real.sq_sqrt h0]

/-- **Theorem 2 (iii), the saving.** With `ϱ = v_X / σ_AB²(1)` the share of
the reference, `σ_AB²(1) / σ_AB²(K) = (ϱ + (1 - ϱ) / K)⁻¹`, which for
`K ≥ 1` is at most `K`, and at most `1 / ϱ` when `ϱ > 0`. -/
theorem saving_eq {vX vG K : ℝ} (hX : 0 ≤ vX) (hG : 0 ≤ vG) (h1 : 0 < vX + vG) (hK : 1 ≤ K) :
    let ρ := vX / sigmaSq vX vG 1
    sigmaSq vX vG 1 / sigmaSq vX vG K = (ρ + (1 - ρ) / K)⁻¹ ∧
      (ρ + (1 - ρ) / K)⁻¹ ≤ K ∧ (0 < ρ → (ρ + (1 - ρ) / K)⁻¹ ≤ 1 / ρ) := by
  have hK0 : 0 < K := by linarith
  have e1 : sigmaSq vX vG 1 = vX + vG := by unfold sigmaSq; ring
  intro ρ
  have hρ : ρ = vX / (vX + vG) := by simp only [ρ, e1]
  have hρ0 : 0 ≤ ρ := by rw [hρ]; positivity
  have hρ1 : ρ ≤ 1 := by rw [hρ, div_le_one h1]; linarith
  have hs : ρ + (1 - ρ) / K = sigmaSq vX vG K / (vX + vG) := by
    rw [hρ]
    unfold sigmaSq
    field_simp
    ring
  have hlow : 1 / K ≤ ρ + (1 - ρ) / K := by
    have : ρ + (1 - ρ) / K = 1 / K + ρ * (1 - 1 / K) := by field_simp; ring
    rw [this]
    have h2 : 1 / K ≤ 1 := by rw [div_le_one hK0]; exact hK
    nlinarith [mul_nonneg hρ0 (sub_nonneg.mpr h2)]
  have hKi : 0 < 1 / K := by positivity
  refine ⟨?_, ?_, ?_⟩
  · rw [hs, e1, inv_div]
  · rw [inv_le_comm₀ (lt_of_lt_of_le hKi hlow) hK0, inv_eq_one_div]
    exact hlow
  · intro hpos
    rw [one_div]
    apply inv_anti₀ hpos
    have : 0 ≤ (1 - ρ) / K := div_nonneg (by linarith) hK0.le
    linarith

open Filter Topology in
/-- **Theorem 2 (iii), the real rows.** If the minimum detectable differences
`m₁`, `m_K` at one and at `K` generated rows per real row satisfy
`n^{1/2} m(n) → k σ_AB(·)`, the real rows needed for a difference `Δ` are in
the ratio `σ_AB²(1) / σ_AB²(K) = S(K)` as `Δ → 0⁺`. -/
theorem rows_ratio_tendsto {m₁ mK : ℕ → ℝ} {k s₁ sK : ℝ} (hk : 0 < k) (hs₁ : 0 < s₁)
    (hsK : 0 < sK) (h1 : ∀ n, 1 ≤ n → 0 < m₁ n) (hK : ∀ n, 1 ≤ n → 0 < mK n)
    (hl1 : Tendsto (fun n : ℕ => √(n : ℝ) * m₁ n) atTop (𝓝 (k * s₁)))
    (hlK : Tendsto (fun n : ℕ => √(n : ℝ) * mK n) atTop (𝓝 (k * sK))) :
    Tendsto (fun Δ => (Design.nstar m₁ Δ : ℝ) / Design.nstar mK Δ) (𝓝[>] 0)
      (𝓝 (s₁ ^ 2 / sK ^ 2)) := by
  have a := Design.nstar_mul_sq_tendsto (mul_pos hk hs₁) h1 hl1
  have b := Design.nstar_mul_sq_tendsto (mul_pos hk hsK) hK hlK
  have hb : (k * sK) ^ 2 ≠ 0 := by positivity
  have h := a.div b hb
  have e : (k * s₁) ^ 2 / (k * sK) ^ 2 = s₁ ^ 2 / sK ^ 2 := by field_simp; ring
  rw [e] at h
  refine h.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with Δ hΔ
  have hΔ0 : (Δ : ℝ) ^ 2 ≠ 0 := pow_ne_zero 2 (ne_of_gt hΔ)
  simp only [Pi.div_apply]
  exact mul_div_mul_right _ _ hΔ0

end Variance

end Unequal
end CertgenBridge
