import BridgeConcentration
import BridgeEmpirical
import Mathlib.Analysis.Convex.Basic

/-!
# The geometry of the empirical potential (Theorem 1 (iii), first half)

The potential `u` of a sample against another one is a minimum of finitely
many functions `s ↦ ‖s - y‖² - v y`, and a point `T s` that attains it plays
the part of the gradient. This file proves, without probability,

* semiconcavity and the monotonicity of `T` (`semiconcave`,
  `monotone_contact`);
* that a displacement `‖s - T s‖` is at most twice that of every sample point
  in a ball near `s`, up to the scale `l` (`displacement_le`, `ball_near`,
  `displacement_sq_le`);

and, for a law `P` that is `Regular` on the convex set `K`,

* `E_P δ² ≤ 8 l² + 8 (c₂ / c₁) D²` (`E_displacement_sq_le`);
* a Poincaré inequality for the potential, `E (u(s) - u(t))₊² ≤ 8 R² c₃ E_P δ²`
  for two independent draws (`E_E_increment_sq_le`), by summing the increments
  of `u` along the segment from `t` to `s`: no differentiability is used.
-/

open Finset
open scoped InnerProductSpace

namespace CertgenBridge
namespace NullRate

open Certgen CertgenBridge.Expect CertgenBridge.Assignment CertgenBridge.Bracket
open CertgenBridge.Concentration CertgenBridge.Empirical

/-! ## The geometry of a pair of potentials -/

section Geometry

variable {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- **Semiconcavity**: if `b` attains the minimum that defines `u a`, then
`u z ≤ u a + 2 ⟨a - b, z - a⟩ + ‖z - a‖²`. -/
theorem semiconcave {u v : F → ℝ} {a b z : F} (hab : u a + v b = ‖a - b‖ ^ 2)
    (hz : u z + v b ≤ ‖z - b‖ ^ 2) :
    u z ≤ u a + 2 * ⟪a - b, z - a⟫_ℝ + ‖z - a‖ ^ 2 := by
  have h : ‖z - b‖ ^ 2 = ‖a - b‖ ^ 2 + 2 * ⟪a - b, z - a⟫_ℝ + ‖z - a‖ ^ 2 := by
    rw [← norm_add_sq_real]
    congr 2
    abel
  linarith

theorem potential_sub_le {u v : F → ℝ} {a b z : F} (hab : u a + v b = ‖a - b‖ ^ 2)
    (hz : u z + v b ≤ ‖z - b‖ ^ 2) :
    u z - u a ≤ 2 * ‖a - b‖ * ‖z - a‖ + ‖z - a‖ ^ 2 := by
  have h1 := semiconcave hab hz
  have h2 := real_inner_le_norm (a - b) (z - a)
  linarith

/-- **Monotonicity** of the points that attain the minima. -/
theorem monotone_contact {u v : F → ℝ} {a b z c : F} (hab : u a + v b = ‖a - b‖ ^ 2)
    (hzc : u z + v c = ‖z - c‖ ^ 2) (h1 : u z + v b ≤ ‖z - b‖ ^ 2)
    (h2 : u a + v c ≤ ‖a - c‖ ^ 2) : 0 ≤ ⟪c - b, z - a⟫_ℝ := by
  have e : 2 * ⟪c - b, z - a⟫_ℝ
      = ‖z - b‖ ^ 2 + ‖a - c‖ ^ 2 - ‖a - b‖ ^ 2 - ‖z - c‖ ^ 2 := by
    rw [norm_sub_sq_real, norm_sub_sq_real, norm_sub_sq_real, norm_sub_sq_real]
    simp only [inner_sub_left, inner_sub_right]
    rw [real_inner_comm c z, real_inner_comm c a, real_inner_comm b z, real_inner_comm b a]
    ring
  linarith

/-- **Displacements of neighbours**: near the point half a length `ℓ` from `a`
towards `b`, displacements are at least half that of `a`, up to `ℓ`. -/
theorem displacement_le {a b z c : F} {l : ℝ} (hl : 0 < l) (hδ : l ≤ ‖a - b‖)
    (hmono : 0 ≤ ⟪c - b, z - a⟫_ℝ)
    (hz : ‖z - (a + (l / (2 * ‖a - b‖)) • (b - a))‖ ≤ l / 8) :
    ‖a - b‖ ≤ 2 * ‖z - c‖ + 2 * l ∧ ‖z - a‖ ≤ l := by
  set δ := ‖a - b‖ with hδdef
  have hδ0 : 0 < δ := lt_of_lt_of_le hl hδ
  have hd : ‖b - a‖ = δ := norm_sub_rev b a
  set r := z - (a + (l / (2 * δ)) • (b - a)) with hr
  have hw : z - a = (l / (2 * δ)) • (b - a) + r := by rw [hr]; abel
  have hhalf : ‖(l / (2 * δ)) • (b - a)‖ = l / 2 := by
    rw [norm_smul, hd, Real.norm_of_nonneg (by positivity)]
    field_simp
    ring
  have hup : ‖z - a‖ ≤ 5 * l / 8 := by
    rw [hw]
    refine (norm_add_le _ _).trans ?_
    rw [hhalf]
    linarith
  have hlow : 3 * l / 8 ≤ ‖z - a‖ := by
    have h1 : ‖(l / (2 * δ)) • (b - a)‖ ≤ ‖z - a‖ + ‖r‖ := by
      have : (l / (2 * δ)) • (b - a) = (z - a) - r := by rw [hw]; abel
      rw [this]
      exact norm_sub_le _ _
    rw [hhalf] at h1
    linarith
  refine ⟨?_, by linarith⟩
  have hin : 3 * δ * l / 8 ≤ ⟪b - a, z - a⟫_ℝ := by
    rw [hw, inner_add_right, real_inner_smul_right, real_inner_self_eq_norm_sq, hd]
    have h1 : -(δ * (l / 8)) ≤ ⟪b - a, r⟫_ℝ := by
      have h2 := abs_real_inner_le_norm (b - a) r
      rw [hd] at h2
      have h3 := (abs_le.mp h2).1
      have h4 : δ * ‖r‖ ≤ δ * (l / 8) := mul_le_mul_of_nonneg_left hz hδ0.le
      linarith
    have h5 : l / (2 * δ) * δ ^ 2 = l * δ / 2 := by field_simp; ring
    rw [h5]
    linarith
  have hsplit : ⟪c - z, z - a⟫_ℝ = ⟪c - b, z - a⟫_ℝ + ⟪b - a, z - a⟫_ℝ - ‖z - a‖ ^ 2 := by
    rw [← real_inner_self_eq_norm_sq, ← inner_add_left, ← inner_sub_left]
    congr 1
    abel
  have hcs := real_inner_le_norm (c - z) (z - a)
  rw [norm_sub_rev c z] at hcs
  set W := ‖z - a‖ with hW
  have hW0 : 0 < W := by linarith
  have h6 : δ * W / 2 ≤ 3 * δ * l / 8 := by nlinarith
  have h7 : (δ / 2 - W) * W ≤ ‖z - c‖ * W := by nlinarith
  have h8 := le_of_mul_le_mul_right h7 hW0
  linarith

/-- **Balls inside the convex set**: the image of a ball of `K` under a
contraction towards a point `p` of `K` is a ball in `K` near `p`. -/
theorem ball_near {K : Set F} (hK : Convex ℝ K) {R r l : ℝ} (hD : DiamLE K R) {b₀ : F}
    (hb : ∀ z, ‖z - b₀‖ ≤ r → z ∈ K) (hR : 0 < R) (hl : 0 < l) (hlR : l ≤ R)
    {p : F} (hp : p ∈ K) {z : F} (hz : ‖z - (p + (l / (8 * R)) • (b₀ - p))‖ ≤ r / (8 * R) * l) :
    z ∈ K ∧ ‖z - p‖ ≤ l / 8 := by
  set η := l / (8 * R) with hη
  have hη0 : 0 < η := by positivity
  have hη1 : η ≤ 1 := by
    rw [hη, div_le_one (by positivity)]
    linarith
  set b := b₀ + η⁻¹ • (z - (p + η • (b₀ - p))) with hbdef
  have hbK : b ∈ K := by
    apply hb
    rw [hbdef, add_sub_cancel_left, norm_smul, Real.norm_of_nonneg (by positivity)]
    rw [inv_mul_le_iff₀ hη0]
    refine hz.trans (le_of_eq ?_)
    rw [hη]
    field_simp
    ring
  have hzb : z = p + η • (b - p) := by
    rw [hbdef, show b₀ + η⁻¹ • (z - (p + η • (b₀ - p))) - p
      = (b₀ - p) + η⁻¹ • (z - (p + η • (b₀ - p))) by abel, smul_add, smul_smul,
      mul_inv_cancel₀ hη0.ne', one_smul]
    abel
  constructor
  · rw [hzb]
    exact hK.add_smul_sub_mem hp hbK ⟨hη0.le, hη1⟩
  · rw [hzb, add_sub_cancel_left, norm_smul, Real.norm_of_nonneg hη0.le]
    calc η * ‖b - p‖ ≤ η * R := mul_le_mul_of_nonneg_left (hD b hbK p hp) hη0.le
      _ = l / 8 := by rw [hη]; field_simp; ring

end Geometry

/-! ## One side of the problem on the good event -/

section OneSide

variable {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- The indicator of the closed ball of radius `r` about `c`. -/
noncomputable def ind (c : F) (r : ℝ) (a : F) : ℝ := if ‖a - c‖ ≤ r then 1 else 0

omit [InnerProductSpace ℝ F] in
theorem ind_nonneg (c : F) (r : ℝ) (a : F) : 0 ≤ ind c r a := by
  unfold ind; split_ifs <;> norm_num

omit [InnerProductSpace ℝ F] in
theorem ind_symm (c : F) (r : ℝ) (a : F) : ind c r a = ind a r c := by
  unfold ind; rw [norm_sub_rev]

omit [InnerProductSpace ℝ F] in
theorem ind_of_le {c a : F} {r : ℝ} (h : ‖a - c‖ ≤ r) : ind c r a = 1 := if_pos h

omit [InnerProductSpace ℝ F] in
theorem ind_of_not_le {c a : F} {r : ℝ} (h : ¬ ‖a - c‖ ≤ r) : ind c r a = 0 := if_neg h

/-- What the proof uses of the potential `u` of a sample `x` against the other
sample: `T s` is a point of the other sample that attains the minimum
defining `u s`, and `τ i` the point assigned to `x i`. -/
structure Side {n : ℕ} (K : Set F) (x : Fin n → F) (u v : F → ℝ) (T : F → F) (τ : Fin n → F) :
    Prop where
  memx : ∀ i, x i ∈ K
  memT : ∀ s, T s ∈ K
  contT : ∀ s, u s + v (T s) = ‖s - T s‖ ^ 2
  contτ : ∀ i, u (x i) + v (τ i) = ‖x i - τ i‖ ^ 2
  feasT : ∀ s t, u s + v (T t) ≤ ‖s - T t‖ ^ 2
  feasτ : ∀ s i, u s + v (τ i) ≤ ‖s - τ i‖ ^ 2

/-- What the proof uses of a law `P` with a density bounded above and below by
positive constants on the convex set `K` and zero outside it, at the scale
`l`, with `q = l^p`: it is carried by `K`; a ball of radius `l` has mass at
most `c₂ q`, and one of radius `κ l` inside `K` at least `c₁ q`; and the order
of two independent draws can be exchanged (Fubini). -/
structure Regular (P : Law F) (K : Set F) (c₁ c₂ κ q l : ℝ) : Prop where
  mono : ∀ f g : F → ℝ, (∀ s ∈ K, f s ≤ g s) → P.E f ≤ P.E g
  mass_le : ∀ s ∈ K, P.E (ind s l) ≤ c₂ * q
  mass_ge : ∀ c, (∀ z, ‖z - c‖ ≤ κ * l → z ∈ K) → c₁ * q ≤ P.E (ind c (κ * l))
  fubini : ∀ h : F → F → ℝ, P.E (fun s => P.E (fun t => h s t)) = P.E (fun t => P.E (fun s => h s t))

/-- Contracting `K` towards one of its points by a factor at least `1/2` raises
the mean squared displacement `E_P ‖a - T a‖²` by at most the factor `c₃`. For
a density between `α` and `β` on `K ⊂ ℝ^p` a change of variables gives
`c₃ = 2^p β / α`. -/
def Contracts (P : Law F) (K : Set F) (T : F → F) (c₃ : ℝ) : Prop :=
  ∀ c ∈ K, ∀ s : ℝ, 1 / 2 ≤ s → s ≤ 1 →
    P.E (fun a => ‖(c + s • (a - c)) - T (c + s • (a - c))‖ ^ 2)
      ≤ c₃ * P.E (fun a => ‖a - T a‖ ^ 2)

/-- The event `G` for one sample: every ball of radius `κ l` in `K` holds at
least `c₁ n q` of its points, and every ball of radius `l` about a point of
`K` at most `c₂ n q`. -/
structure Count {n : ℕ} (K : Set F) (x : Fin n → F) (c₁ c₂ κ q l : ℝ) : Prop where
  low : ∀ c, (∀ z, ‖z - c‖ ≤ κ * l → z ∈ K) → c₁ * n * q ≤ ∑ i, ind c (κ * l) (x i)
  up : ∀ s ∈ K, ∑ i, ind s l (x i) ≤ c₂ * n * q

variable {n : ℕ} {K : Set F} {x : Fin n → F} {u v : F → ℝ} {T : F → F} {τ : Fin n → F}
  {P : Law F} {c₁ c₂ c₃ q l r R : ℝ} {b₀ : F}

/-- The displacement at any point of `K` is controlled by those of the sample
points nearby. -/
theorem displacement_sq_le (hn : 0 < n) (hS : Side K x u v T τ) (hK : Convex ℝ K)
    (hD : DiamLE K R) (hb : ∀ z, ‖z - b₀‖ ≤ r → z ∈ K) (hR : 0 < R) (hl : 0 < l)
    (hlR : l ≤ R) (hc₁ : 0 < c₁) (hq : 0 < q) (hC : Count K x c₁ c₂ (r / (8 * R)) q l)
    {s : F} (hs : s ∈ K) :
    ‖s - T s‖ ^ 2 ≤ 8 * l ^ 2
      + 8 / (c₁ * n * q) * ∑ i, ind s l (x i) * ‖x i - τ i‖ ^ 2 := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hN : 0 < c₁ * n * q := by positivity
  have hsum0 : 0 ≤ ∑ i, ind s l (x i) * ‖x i - τ i‖ ^ 2 :=
    Finset.sum_nonneg (fun i _ => mul_nonneg (ind_nonneg _ _ _) (sq_nonneg _))
  have hterm0 : 0 ≤ 8 / (c₁ * n * q) * ∑ i, ind s l (x i) * ‖x i - τ i‖ ^ 2 := by positivity
  rcases lt_or_le ‖s - T s‖ l with hlt | hge
  · have : ‖s - T s‖ ^ 2 ≤ l ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hlt.le 2
    nlinarith [sq_nonneg l]
  set δ := ‖s - T s‖ with hδ
  have hδ0 : 0 < δ := lt_of_lt_of_le hl hge
  set p := s + (l / (2 * δ)) • (T s - s) with hp
  have hpK : p ∈ K := by
    refine hK.add_smul_sub_mem hs (hS.memT s) ⟨by positivity, ?_⟩
    rw [div_le_one (by positivity)]
    linarith
  set c := p + (l / (8 * R)) • (b₀ - p) with hc
  have hball : ∀ z, ‖z - c‖ ≤ r / (8 * R) * l → z ∈ K ∧ ‖z - p‖ ≤ l / 8 := fun z hz =>
    ball_near hK hD hb hR hl hlR hpK hz
  have hlow := hC.low c (fun z hz => (hball z hz).1)
  have hpt : ∀ i, ind c (r / (8 * R) * l) (x i) * (δ ^ 2 - 8 * l ^ 2)
      ≤ 8 * (ind s l (x i) * ‖x i - τ i‖ ^ 2) := by
    intro i
    by_cases hi : ‖x i - c‖ ≤ r / (8 * R) * l
    · have hm := monotone_contact (hS.contT s) (hS.contτ i) (hS.feasT _ _) (hS.feasτ _ _)
      obtain ⟨h1, h2⟩ := displacement_le hl hge hm (hball _ hi).2
      rw [ind_of_le hi, ind_of_le h2, one_mul, one_mul]
      have h3 : δ ^ 2 ≤ (2 * ‖x i - τ i‖ + 2 * l) ^ 2 := pow_le_pow_left₀ hδ0.le h1 2
      nlinarith [sq_nonneg (‖x i - τ i‖ - l)]
    · rw [ind_of_not_le hi, zero_mul]
      exact mul_nonneg (by norm_num) (mul_nonneg (ind_nonneg _ _ _) (sq_nonneg _))
  have hsum := Finset.sum_le_sum (fun i (_ : i ∈ Finset.univ) => hpt i)
  rw [← Finset.sum_mul, ← Finset.mul_sum] at hsum
  rcases le_or_lt (δ ^ 2 - 8 * l ^ 2) 0 with hneg | hpos
  · linarith
  · have h1 : c₁ * n * q * (δ ^ 2 - 8 * l ^ 2) ≤ 8 * ∑ i, ind s l (x i) * ‖x i - τ i‖ ^ 2 :=
      (mul_le_mul_of_nonneg_right hlow hpos.le).trans hsum
    have h2 : δ ^ 2 - 8 * l ^ 2
        ≤ 8 / (c₁ * n * q) * ∑ i, ind s l (x i) * ‖x i - τ i‖ ^ 2 := by
      rw [div_mul_eq_mul_div, le_div_iff₀ hN]
      linarith
    linarith

/-- **The displacement under `P`**: `E_P δ² ≤ 8 l² + 8 (c₂ / c₁) D²`. -/
theorem E_displacement_sq_le (hn : 0 < n) (hS : Side K x u v T τ) (hK : Convex ℝ K)
    (hD : DiamLE K R) (hb : ∀ z, ‖z - b₀‖ ≤ r → z ∈ K) (hR : 0 < R) (hl : 0 < l)
    (hlR : l ≤ R) (hc₁ : 0 < c₁) (hq : 0 < q) (hC : Count K x c₁ c₂ (r / (8 * R)) q l)
    (hP : Regular P K c₁ c₂ (r / (8 * R)) q l) :
    P.E (fun s => ‖s - T s‖ ^ 2)
      ≤ 8 * l ^ 2 + 8 * (c₂ / c₁) * ((∑ i, ‖x i - τ i‖ ^ 2) / n) := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hN : 0 < c₁ * n * q := by positivity
  refine (hP.mono _ _ (fun s hs =>
    displacement_sq_le hn hS hK hD hb hR hl hlR hc₁ hq hC hs)).trans ?_
  rw [P.add, P.const, law_mul_left, law_sum]
  have h1 : ∑ i, P.E (fun s => ind s l (x i) * ‖x i - τ i‖ ^ 2)
      ≤ ∑ i, c₂ * q * ‖x i - τ i‖ ^ 2 := by
    refine Finset.sum_le_sum (fun i _ => ?_)
    rw [law_congr P (g := fun s => ‖x i - τ i‖ ^ 2 * ind (x i) l s)
      (fun s => by rw [ind_symm, mul_comm]), law_mul_left, mul_comm]
    exact mul_le_mul_of_nonneg_right (hP.mass_le _ (hS.memx i)) (sq_nonneg _)
  have h2 := mul_le_mul_of_nonneg_left h1 (show 0 ≤ 8 / (c₁ * n * q) by positivity)
  rw [← Finset.mul_sum] at h2
  have h3 : 8 / (c₁ * n * q) * (c₂ * q * ∑ i, ‖x i - τ i‖ ^ 2)
      = 8 * (c₂ / c₁) * ((∑ i, ‖x i - τ i‖ ^ 2) / n) := by
    field_simp
    ring
  rw [h3] at h2
  linarith

/-- **The increment along a segment**, in `N` steps. -/
theorem segment_sq_le (hS : Side K x u v T τ) (hD : DiamLE K R)
    {s t : F} (hs : s ∈ K) (ht : t ∈ K) {N : ℕ} (hN : 0 < N) :
    max (u s - u t) 0 ^ 2
      ≤ 8 * R ^ 2 / N * (∑ k ∈ range N, ‖(t + ((k : ℝ) / N) • (s - t))
          - T (t + ((k : ℝ) / N) • (s - t))‖ ^ 2) + 2 * R ^ 4 / N ^ 2 := by
  have hN' : (0 : ℝ) < N := Nat.cast_pos.mpr hN
  have hst : ‖s - t‖ ≤ R := hD s hs t ht
  have hR0 : 0 ≤ R := (norm_nonneg _).trans hst
  set p : ℕ → F := fun k => t + ((k : ℝ) / N) • (s - t) with hp
  have hstep : ∀ k, u (p (k + 1)) - u (p k) ≤ 2 * R / N * ‖p k - T (p k)‖ + R ^ 2 / N ^ 2 := by
    intro k
    have h1 := potential_sub_le (hS.contT (p k)) (hS.feasT (p (k + 1)) (p k))
    have h2 : p (k + 1) - p k = (1 / (N : ℝ)) • (s - t) := by
      simp only [hp]
      rw [add_sub_add_left_eq_sub, ← sub_smul]
      congr 1
      push_cast
      ring
    have h3 : ‖p (k + 1) - p k‖ ≤ R / N := by
      rw [h2, norm_smul, Real.norm_of_nonneg (by positivity), one_div, inv_mul_eq_div]
      exact div_le_div_of_nonneg_right hst hN'.le
    have h4 : ‖p (k + 1) - p k‖ ^ 2 ≤ R ^ 2 / N ^ 2 := by
      rw [← div_pow]
      exact pow_le_pow_left₀ (norm_nonneg _) h3 2
    have h5 : 2 * ‖p k - T (p k)‖ * ‖p (k + 1) - p k‖ ≤ 2 * ‖p k - T (p k)‖ * (R / N) :=
      mul_le_mul_of_nonneg_left h3 (by positivity)
    calc u (p (k + 1)) - u (p k) ≤ 2 * ‖p k - T (p k)‖ * (R / N) + R ^ 2 / N ^ 2 := by linarith
      _ = _ := by ring
  have hend : p N = s := by
    simp only [hp]
    rw [div_self hN'.ne', one_smul]
    abel
  have hstart : p 0 = t := by
    simp only [hp]
    simp
  have htel : u s - u t = ∑ k ∈ range N, (u (p (k + 1)) - u (p k)) := by
    rw [Finset.sum_range_sub (fun k => u (p k)) N, hend, hstart]
  have hle : u s - u t ≤ 2 * R / N * (∑ k ∈ range N, ‖p k - T (p k)‖) + R ^ 2 / N := by
    rw [htel]
    refine (Finset.sum_le_sum (fun k _ => hstep k)).trans (le_of_eq ?_)
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_range,
      nsmul_eq_mul]
    field_simp
    ring
  set A := ∑ k ∈ range N, ‖p k - T (p k)‖ with hA
  have hA0 : 0 ≤ A := Finset.sum_nonneg (fun k _ => norm_nonneg _)
  have hX : 0 ≤ 2 * R / N * A := by positivity
  have hY : 0 ≤ R ^ 2 / N := by positivity
  have hmax : max (u s - u t) 0 ≤ 2 * R / N * A + R ^ 2 / N := max_le hle (by linarith)
  have hsq : A ^ 2 ≤ N * ∑ k ∈ range N, ‖p k - T (p k)‖ ^ 2 := by
    have := Finset.sum_mul_sq_le_sq_mul_sq (range N) (fun _ => (1 : ℝ))
      (fun k => ‖p k - T (p k)‖)
    simpa using this
  calc max (u s - u t) 0 ^ 2 ≤ (2 * R / N * A + R ^ 2 / N) ^ 2 :=
        pow_le_pow_left₀ (le_max_right _ _) hmax 2
    _ ≤ 2 * (2 * R / N * A) ^ 2 + 2 * (R ^ 2 / N) ^ 2 := by
        nlinarith [sq_nonneg (2 * R / N * A - R ^ 2 / N)]
    _ = 8 * R ^ 2 / N ^ 2 * A ^ 2 + 2 * R ^ 4 / N ^ 2 := by field_simp; ring
    _ ≤ 8 * R ^ 2 / N ^ 2 * (N * ∑ k ∈ range N, ‖p k - T (p k)‖ ^ 2) + 2 * R ^ 4 / N ^ 2 := by
        have := mul_le_mul_of_nonneg_left hsq (show 0 ≤ 8 * R ^ 2 / (N : ℝ) ^ 2 by positivity)
        linarith
    _ = _ := by field_simp; ring

/-- **The spread of the potential under `P`**: for two independent draws,
`E (u(s) - u(t))₊² ≤ 8 R² c₃ E_P δ²`. This is a Poincaré inequality for the
potential, proved by integrating along segments. -/
theorem E_E_increment_sq_le (hS : Side K x u v T τ) (hD : DiamLE K R)
    (hT : Contracts P K T c₃)
    (hP : Regular P K c₁ c₂ (r / (8 * R)) q l) :
    P.E (fun s => P.E (fun t => max (u s - u t) 0 ^ 2))
      ≤ 8 * R ^ 2 * c₃ * P.E (fun s => ‖s - T s‖ ^ 2) := by
  set A := P.E (fun s => ‖s - T s‖ ^ 2) with hA
  have hterm : ∀ (N k : ℕ), 0 < N → k < N →
      P.E (fun s => P.E (fun t => ‖(t + ((k : ℝ) / N) • (s - t))
        - T (t + ((k : ℝ) / N) • (s - t))‖ ^ 2)) ≤ c₃ * A := by
    intro N k hN hk
    have hN' : (0 : ℝ) < N := Nat.cast_pos.mpr hN
    have hk1 : (k : ℝ) / N ≤ 1 := by
      rw [div_le_one hN']
      exact_mod_cast hk.le
    have hk0 : 0 ≤ (k : ℝ) / N := by positivity
    rcases le_total (1 / 2) ((k : ℝ) / N) with h | h
    · rw [hP.fubini]
      refine (hP.mono _ (fun _ => c₃ * A) (fun t ht => ?_)).trans (le_of_eq (P.const _))
      exact hT t ht _ h hk1
    · refine (hP.mono _ (fun _ => c₃ * A) (fun s hs => ?_)).trans (le_of_eq (P.const _))
      refine le_trans (le_of_eq ?_) (hT s hs (1 - (k : ℝ) / N) (by linarith) (by linarith))
      refine law_congr P (fun t => ?_)
      have e : t + ((k : ℝ) / N) • (s - t) = s + (1 - (k : ℝ) / N) • (t - s) := by
        rw [sub_smul, one_smul, smul_sub, smul_sub]
        abel
      rw [e]
  have hall : ∀ N : ℕ, 0 < N → P.E (fun s => P.E (fun t => max (u s - u t) 0 ^ 2))
      ≤ 8 * R ^ 2 * c₃ * A + 2 * R ^ 4 / N ^ 2 := by
    intro N hN
    have hN' : (0 : ℝ) < N := Nat.cast_pos.mpr hN
    have h1 : P.E (fun s => P.E (fun t => max (u s - u t) 0 ^ 2))
        ≤ P.E (fun s => P.E (fun t => 8 * R ^ 2 / N * (∑ k ∈ range N,
          ‖(t + ((k : ℝ) / N) • (s - t)) - T (t + ((k : ℝ) / N) • (s - t))‖ ^ 2)
            + 2 * R ^ 4 / N ^ 2)) :=
      hP.mono _ _ (fun s hs => hP.mono _ _ (fun t ht => segment_sq_le hS hD hs ht hN))
    refine h1.trans ?_
    have h2 : ∀ s, P.E (fun t => 8 * R ^ 2 / N * (∑ k ∈ range N,
          ‖(t + ((k : ℝ) / N) • (s - t)) - T (t + ((k : ℝ) / N) • (s - t))‖ ^ 2)
            + 2 * R ^ 4 / N ^ 2)
        = 8 * R ^ 2 / N * (∑ k ∈ range N, P.E (fun t =>
          ‖(t + ((k : ℝ) / N) • (s - t)) - T (t + ((k : ℝ) / N) • (s - t))‖ ^ 2))
            + 2 * R ^ 4 / N ^ 2 := by
      intro s
      rw [P.add, P.const, law_mul_left, law_sum]
    rw [law_congr P h2, P.add, P.const, law_mul_left, law_sum]
    have h3 := Finset.sum_le_sum (fun k (hk : k ∈ range N) => hterm N k hN (Finset.mem_range.mp hk))
    rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at h3
    have h4 := mul_le_mul_of_nonneg_left h3 (show 0 ≤ 8 * R ^ 2 / (N : ℝ) by positivity)
    have h5 : 8 * R ^ 2 / (N : ℝ) * (N * (c₃ * A)) = 8 * R ^ 2 * c₃ * A := by field_simp; ring
    rw [h5] at h4
    linarith
  refine le_of_forall_pos_le_add (fun ε hε => ?_)
  obtain ⟨N, hN⟩ := exists_nat_gt (2 * R ^ 4 / ε)
  have hN0 : (0 : ℝ) ≤ 2 * R ^ 4 / ε := by positivity
  have hNpos : (0 : ℝ) < N := lt_of_le_of_lt hN0 hN
  have hN1 : (1 : ℝ) ≤ N := by exact_mod_cast (Nat.cast_pos.mp hNpos)
  refine (hall N (Nat.cast_pos.mp hNpos)).trans ?_
  have h6 : 2 * R ^ 4 / (N : ℝ) ^ 2 ≤ ε := by
    rw [div_le_iff₀ (by positivity)]
    rw [div_lt_iff₀ hε] at hN
    have h7 : (N : ℝ) * ε ≤ ε * (N : ℝ) ^ 2 := by
      have h8 : (N : ℝ) ≤ (N : ℝ) ^ 2 := by nlinarith
      rw [mul_comm]
      exact mul_le_mul_of_nonneg_left h8 hε.le
    linarith
  linarith

end OneSide

end NullRate
end CertgenBridge
