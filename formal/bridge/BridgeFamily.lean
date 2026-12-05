import BridgeBracket
import CertgenFormal.Moments

/-!
# The scalar-affine family (Corollaries 1 and 2, Proposition 4)

`T y = m + v + λ (y - m)` dilates the data law `P` about its mean `m` by
`λ ≥ 0` and translates it by `v`; `Q = T#P`. Everything below is proved in
an arbitrary real inner product space from the four laws of the expectation
interface.

* **Corollary 1, the distance** (`w2sq_family`):
  `W₂²(P, T#P) = ‖v‖² + (1 - λ)² τ²` with `τ² = E ‖Y - m‖²`. Every coupling
  costs at least this (`coupling_cost_ge`, a mean–spread bound proved with
  the Cauchy–Schwarz inequality), and the coupling `(Y, T Y)` costs exactly
  this. No appeal to Brenier's theorem is needed.
* **Corollary 1, the plug-in distance** (`E_D2_family`,
  `E_D2_family_floor`, `geometric_correction`, `arithmetic_correction`):
  `E D²(X, TY) = W₂² + λ φ₂,P(n)`, `φ₂,Q(n) = λ² φ₂,P(n)`, the geometric
  correction is exact and the arithmetic one is off by `-(1-λ)² φ₂,P / 2`.
  Only the means and spreads of the sample points are used.
* **Corollary 1, the one-sided and hedged corrections** (`one_sided_corrections`,
  `hedged_correction`): subtracting the floor of `P` leaves the bias
  `(λ - 1) φ₂,P`, subtracting that of `Q` leaves `λ (1 - λ) φ₂,P`; these are
  the expectations of the centred estimators of Papp and Sherlock, and the
  larger of the two, the hedged one, is `|1 - λ| min(1, λ) φ₂,P ≥ 0`.
* **Corollary 2** (`underdispersion_min`, `underdispersion_lt`,
  `mew_minimiser`).
* **Proposition 4** (`translation_mean_var`): `E D²_v = E D²_0 + ‖v‖²` and
  `Var D²_v = Var D²_0 + 8 v'Σv / n`, from the antisymmetry of the core
  (`Moments.antisym_mean_zero`, `Moments.sym_antisym_product`) and the
  second moment of a sum of orthogonal terms.
-/

open scoped InnerProductSpace

namespace CertgenBridge
namespace Family

open Certgen CertgenBridge.Expect CertgenBridge.Assignment CertgenBridge.Bracket

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-! ## A mean–spread lower bound for couplings -/

section Coupling

variable {Ω : Type*} [Expectation ℝ Ω]

/-- `m` is the mean of the random vector `U`: `E ⟨w, U - m⟩ = 0` for every
`w`. -/
def HasMean (U : Ω → E) (m : E) : Prop := ∀ w : E, Expect.E (fun ω => ⟪w, U ω - m⟫_ℝ) = 0

/-- The spread `E ‖U - m‖²`. -/
noncomputable def spread (U : Ω → E) (m : E) : ℝ := Expect.E (fun ω => ‖U ω - m‖ ^ 2)

omit [InnerProductSpace ℝ E] in
theorem spread_nonneg (U : Ω → E) (m : E) : 0 ≤ spread U m :=
  E_nonneg (fun _ => sq_nonneg _)

omit [Expectation ℝ Ω] in
theorem norm_sq_expand (a b d : E) :
    ‖a - b + d‖ ^ 2 = ‖a‖ ^ 2 + (‖b‖ ^ 2 + (-(2 * ⟪a, b⟫_ℝ) + (2 * ⟪d, a⟫_ℝ
      + (-(2 * ⟪d, b⟫_ℝ) + ‖d‖ ^ 2)))) := by
  rw [← real_inner_self_eq_norm_sq, ← real_inner_self_eq_norm_sq,
    ← real_inner_self_eq_norm_sq, ← real_inner_self_eq_norm_sq]
  simp only [inner_add_left, inner_add_right, inner_sub_left, inner_sub_right]
  rw [real_inner_comm a d, real_inner_comm b d, real_inner_comm a b]
  ring

/-- **Every coupling of two laws costs at least the squared distance of their
means plus the squared difference of their spreads' roots.** -/
theorem coupling_cost_ge {U V : Ω → E} {mU mV : E} (hU : HasMean U mU) (hV : HasMean V mV) :
    ‖mU - mV‖ ^ 2 + (√(spread U mU) - √(spread V mV)) ^ 2
      ≤ Expect.E (fun ω => ‖U ω - V ω‖ ^ 2) := by
  set A := spread U mU with hA
  set B := spread V mV with hB
  have hA0 : 0 ≤ A := spread_nonneg U mU
  have hB0 : 0 ≤ B := spread_nonneg V mV
  have hpt : ∀ ω, ‖U ω - V ω‖ ^ 2 = ‖U ω - mU‖ ^ 2 + (‖V ω - mV‖ ^ 2
      + (-(2 * ⟪U ω - mU, V ω - mV⟫_ℝ) + (2 * ⟪mU - mV, U ω - mU⟫_ℝ
        + (-(2 * ⟪mU - mV, V ω - mV⟫_ℝ) + ‖mU - mV‖ ^ 2)))) := by
    intro ω
    rw [← norm_sq_expand]
    congr 2
    abel
  have hE : Expect.E (fun ω => ‖U ω - V ω‖ ^ 2)
      = A + (B + (-(2 * Expect.E (fun ω => ⟪U ω - mU, V ω - mV⟫_ℝ)) + ‖mU - mV‖ ^ 2)) := by
    rw [E_congr hpt, E_add, E_add, E_add, E_add, E_add, E_neg, E_neg, E_mul_left, E_mul_left,
      E_mul_left, hU, hV, E_const, hA, hB]
    unfold spread
    ring
  have hcs : Expect.E (fun ω => ⟪U ω - mU, V ω - mV⟫_ℝ) ≤ √A * √B := by
    calc Expect.E (fun ω => ⟪U ω - mU, V ω - mV⟫_ℝ)
        ≤ Expect.E (fun ω => ‖U ω - mU‖ * ‖V ω - mV‖) :=
          E_mono (fun ω => real_inner_le_norm _ _)
      _ ≤ √A * √B := E_mul_le (fun ω => ‖U ω - mU‖) (fun ω => ‖V ω - mV‖)
  rw [hE]
  have e1 := Real.sq_sqrt hA0
  have e2 := Real.sq_sqrt hB0
  nlinarith

end Coupling

/-! ## Corollary 1: the distance on the family -/

/-- The image law `T#P`. -/
noncomputable def push (T : E → E) (P : Law E) : Law E where
  E f := P.E (fun y => f (T y))
  mono h := P.mono (fun y => h (T y))
  add := P.add
  const c := P.const c
  smul c f := P.smul c (fun y => f (T y))

/-- The coupling `(Y, T Y)` of `P` and `T#P`. -/
noncomputable def graph (T : E → E) (P : Law E) : Law (E × E) where
  E h := P.E (fun y => h (y, T y))
  mono h := P.mono (fun y => h (y, T y))
  add := P.add
  const c := P.const c
  smul c f := P.smul c (fun y => f (y, T y))

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] in
theorem graph_isCoupling (T : E → E) (P : Law E) : IsCoupling (graph T P) P (push T P) :=
  ⟨fun _ => rfl, fun _ => rfl⟩

theorem aff_sub_center (m v : E) (l : ℝ) (y : E) :
    aff m v l y - (m + v) = l • (y - m) := by
  unfold aff; abel

theorem sub_aff (m v : E) (l : ℝ) (y : E) :
    y - aff m v l y = (1 - l) • (y - m) - v := by
  unfold aff
  rw [sub_smul, one_smul]
  abel

/-- **Corollary 1, the distance.** If `P` has mean `m` and spread `τ²`, then
`W₂²(P, T#P) = ‖v‖² + (1 - λ)² τ²` for `T y = m + v + λ (y - m)`, `λ ≥ 0`. -/
theorem w2sq_family (P : Law E) {m : E} (hm : ∀ w : E, P.E (fun y => ⟪w, y - m⟫_ℝ) = 0)
    (v : E) {l : ℝ} (hl : 0 ≤ l) :
    w2sq P (push (aff m v l) P) = ‖v‖ ^ 2 + (1 - l) ^ 2 * P.E (fun y => ‖y - m‖ ^ 2) := by
  letI : Expectation ℝ E := P
  set τ2 := P.E (fun y => ‖y - m‖ ^ 2) with hτ2
  have hτ0 : 0 ≤ τ2 := law_nonneg P (fun _ => sq_nonneg _)
  -- the cost of the coupling (Y, T Y)
  have hgraph : tcost (graph (aff m v l) P) = ‖v‖ ^ 2 + (1 - l) ^ 2 * τ2 := by
    show Expect.E (fun y => ‖y - aff m v l y‖ ^ 2) = _
    have hpt : ∀ y, ‖y - aff m v l y‖ ^ 2
        = (1 - l) ^ 2 * ‖y - m‖ ^ 2 + (-(2 * (1 - l)) * ⟪v, y - m⟫_ℝ + ‖v‖ ^ 2) := by
      intro y
      rw [sub_aff]
      generalize y - m = a
      rw [← real_inner_self_eq_norm_sq, ← real_inner_self_eq_norm_sq,
        ← real_inner_self_eq_norm_sq]
      simp only [inner_sub_left, inner_sub_right, real_inner_smul_left, real_inner_smul_right]
      rw [real_inner_comm a v]
      ring
    rw [E_congr hpt, E_add, E_add, E_mul_left, E_mul_left, E_const]
    have h0 : Expect.E (fun y => ⟪v, y - m⟫_ℝ) = 0 := hm v
    rw [h0]
    ring
  apply le_antisymm
  · rw [← hgraph]
    exact w2sq_le_tcost (graph_isCoupling _ P)
  · apply le_w2sq ⟨graph (aff m v l) P, graph_isCoupling _ P⟩
    intro π hπ
    letI : Expectation ℝ (E × E) := π
    have hU : HasMean (Ω := E × E) (fun z => z.1) m := fun w => by
      show π.E (fun z => ⟪w, z.1 - m⟫_ℝ) = 0
      rw [hπ.1 (fun y => ⟪w, y - m⟫_ℝ)]
      exact hm w
    have hV : HasMean (Ω := E × E) (fun z => z.2) (m + v) := fun w => by
      show π.E (fun z => ⟪w, z.2 - (m + v)⟫_ℝ) = 0
      rw [hπ.2 (fun y => ⟪w, y - (m + v)⟫_ℝ)]
      show Expect.E (Ω := E) (fun y => ⟪w, aff m v l y - (m + v)⟫_ℝ) = 0
      have : ∀ y, ⟪w, aff m v l y - (m + v)⟫_ℝ = l * ⟪w, y - m⟫_ℝ := fun y => by
        rw [aff_sub_center, real_inner_smul_right]
      rw [E_congr (Ω := E) this, E_mul_left, show Expect.E (fun y => ⟪w, y - m⟫_ℝ) = 0 from hm w,
        mul_zero]
    have hsU : spread (Ω := E × E) (fun z => z.1) m = τ2 := hπ.1 (fun y => ‖y - m‖ ^ 2)
    have hsV : spread (Ω := E × E) (fun z => z.2) (m + v) = l ^ 2 * τ2 := by
      show π.E (fun z => ‖z.2 - (m + v)‖ ^ 2) = _
      rw [hπ.2 (fun y => ‖y - (m + v)‖ ^ 2)]
      show Expect.E (Ω := E) (fun y => ‖aff m v l y - (m + v)‖ ^ 2) = _
      have : ∀ y, ‖aff m v l y - (m + v)‖ ^ 2 = l ^ 2 * ‖y - m‖ ^ 2 := fun y => by
        rw [aff_sub_center, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]
      rw [E_congr (Ω := E) this, E_mul_left]
    have key := coupling_cost_ge hU hV
    rw [hsU, hsV] at key
    have hsq : √(l ^ 2 * τ2) = l * √τ2 := by
      rw [Real.sqrt_mul (sq_nonneg l), Real.sqrt_sq hl]
    rw [hsq, show m - (m + v) = -v by abel, norm_neg] at key
    have e1 := Real.sq_sqrt hτ0
    have : (√τ2 - l * √τ2) ^ 2 = (1 - l) ^ 2 * τ2 := by
      rw [show √τ2 - l * √τ2 = (1 - l) * √τ2 by ring, mul_pow, e1]
    rw [this] at key
    exact key

/-! ## Corollary 1: the plug-in distance and its corrections -/

section Samples

variable {Ω : Type*} [Expectation ℝ Ω]

/-- **Corollary 1, the expected plug-in distance.** If every point of `X`
and of `Y` has mean `m` and spread `τ²`, then
`E D²(X, T Y) = λ E D²(X, Y) + ‖v‖² + (1 - λ)² τ²` for `λ ≥ 0`. -/
theorem E_D2_family {n : ℕ} (hn : 0 < n) (X Y : Ω → Fin n → E) {m : E} {τ2 : ℝ}
    (hXm : ∀ i, HasMean (fun ω => X ω i) m) (hYm : ∀ i, HasMean (fun ω => Y ω i) m)
    (hXs : ∀ i, spread (fun ω => X ω i) m = τ2) (hYs : ∀ i, spread (fun ω => Y ω i) m = τ2)
    (v : E) {l : ℝ} (hl : 0 ≤ l) :
    Expect.E (fun ω => D2 (X ω) (fun i => aff m v l (Y ω i)))
      = l * Expect.E (fun ω => D2 (X ω) (Y ω)) + (‖v‖ ^ 2 + (1 - l) ^ 2 * τ2) := by
  have hnr : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have hpt : ∀ ω, D2 (X ω) (fun i => aff m v l (Y ω i))
      = l * D2 (X ω) (Y ω) + (1 / (n : ℝ)) * affK (X ω) (Y ω) m v l := by
    intro ω
    unfold D2
    rw [mincost_aff hl]
    field_simp
  have hbx : ∀ i, Expect.E (fun ω => bx m v l (X ω i)) = (1 - l) * τ2 + ‖v‖ ^ 2 := by
    intro i
    unfold bx
    have : ∀ ω, (1 - l) * ‖X ω i - m‖ ^ 2 + ‖v‖ ^ 2 - 2 * ⟪v, X ω i - m⟫_ℝ
        = (1 - l) * ‖X ω i - m‖ ^ 2 + (‖v‖ ^ 2 + (-2) * ⟪v, X ω i - m⟫_ℝ) := fun ω => by ring
    rw [E_congr this, E_add, E_add, E_mul_left, E_mul_left, E_const]
    have h1 : Expect.E (fun ω => ‖X ω i - m‖ ^ 2) = τ2 := hXs i
    have h2 : Expect.E (fun ω => ⟪v, X ω i - m⟫_ℝ) = 0 := hXm i v
    rw [h1, h2]
    ring
  have hcy : ∀ j, Expect.E (fun ω => cy m v l (Y ω j)) = l * (l - 1) * τ2 := by
    intro j
    unfold cy
    rw [E_add, E_mul_left, E_mul_left]
    have h1 : Expect.E (fun ω => ‖Y ω j - m‖ ^ 2) = τ2 := hYs j
    have h2 : Expect.E (fun ω => ⟪v, Y ω j - m⟫_ℝ) = 0 := hYm j v
    rw [h1, h2]
    ring
  have hK : Expect.E (fun ω => affK (X ω) (Y ω) m v l)
      = n * ((1 - l) * τ2 + ‖v‖ ^ 2) + n * (l * (l - 1) * τ2) := by
    unfold affK
    rw [E_add, E_sum, E_sum]
    simp only [hbx, hcy, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [E_congr hpt, E_add, E_mul_left, E_mul_left, hK]
  field_simp
  ring

/-- **Corollary 1, the floor of `Q`.** `E D²(T Y, T Y') = λ² E D²(Y, Y')`. -/
theorem E_D2_family_floor {n : ℕ} (Y Y' : Ω → Fin n → E) (m v : E) (l : ℝ) :
    Expect.E (fun ω => D2 (fun i => aff m v l (Y ω i)) (fun i => aff m v l (Y' ω i)))
      = l ^ 2 * Expect.E (fun ω => D2 (Y ω) (Y' ω)) := by
  rw [← E_mul_left]
  apply E_congr
  intro ω
  unfold D2
  rw [mincost_aff_both, mul_div_assoc]

end Samples

/-- **Corollary 1, the geometric correction is exact**: with bias `λ φ` and
floors `φ` and `λ² φ`, subtracting `(φ · λ²φ)^{1/2}` recovers `W₂²`. -/
theorem geometric_correction {l φ W : ℝ} (hl : 0 ≤ l) (hφ : 0 ≤ φ) :
    (W + l * φ) - √(φ * (l ^ 2 * φ)) = W := by
  rw [show φ * (l ^ 2 * φ) = (l * φ) ^ 2 by ring, Real.sqrt_sq (mul_nonneg hl hφ)]
  ring

/-- **Corollary 1, the arithmetic correction** has bias `-(1 - λ)² φ / 2`. -/
theorem arithmetic_correction (l φ W : ℝ) :
    (W + l * φ) - (φ + l ^ 2 * φ) / 2 = W - (1 - l) ^ 2 * φ / 2 := by
  ring

/-- **Corollary 1, the one-sided corrections.** With bias `λ φ` and floors
`φ` (of `P`) and `λ² φ` (of `Q`), subtracting the floor of `P` leaves the
bias `(λ - 1) φ` and subtracting that of `Q` leaves `λ (1 - λ) φ`. -/
theorem one_sided_corrections (l φ W : ℝ) :
    (W + l * φ) - φ - W = (l - 1) * φ ∧ (W + l * φ) - l ^ 2 * φ - W = l * (1 - l) * φ :=
  ⟨by ring, by ring⟩

/-- **Corollary 1, the hedged correction.** For `λ, φ ≥ 0` the larger of the
two one-sided biases is `|1 - λ| min(1, λ) φ`, which is non-negative: the
larger of the two one-sided corrections never under-estimates `W₂²` on the
family. -/
theorem hedged_correction {l φ : ℝ} (hl : 0 ≤ l) (hφ : 0 ≤ φ) :
    max ((l - 1) * φ) (l * (1 - l) * φ) = |1 - l| * min 1 l * φ ∧
      0 ≤ |1 - l| * min 1 l * φ := by
  refine ⟨?_, by positivity⟩
  rcases le_total l 1 with h | h
  · have h1 : (l - 1) * φ ≤ l * (1 - l) * φ := by nlinarith [mul_nonneg hl hφ]
    rw [max_eq_right h1, abs_of_nonneg (by linarith), min_eq_right h]
    ring
  · have h1 : l * (1 - l) * φ ≤ (l - 1) * φ := by nlinarith [mul_nonneg hl hφ]
    rw [max_eq_left h1, abs_of_nonpos (by linarith), min_eq_left h]
    ring

/-! ## Corollary 2: the reward for under-dispersion -/

/-- **Corollary 2.** Over the dilations, `h(λ) = λ φ + (1 - λ)² τ²` is
minimised at `λ* = 1 - φ / (2 τ²)`, with value `φ (1 - φ / (4 τ²))`. -/
theorem underdispersion_min {φ τ2 : ℝ} (hτ : 0 < τ2) (l : ℝ) :
    (1 - φ / (2 * τ2)) * φ + (1 - (1 - φ / (2 * τ2))) ^ 2 * τ2 ≤ l * φ + (1 - l) ^ 2 * τ2 ∧
      (1 - φ / (2 * τ2)) * φ + (1 - (1 - φ / (2 * τ2))) ^ 2 * τ2
        = φ * (1 - φ / (4 * τ2)) := by
  constructor
  · have key : l * φ + (1 - l) ^ 2 * τ2
        - ((1 - φ / (2 * τ2)) * φ + (1 - (1 - φ / (2 * τ2))) ^ 2 * τ2)
        = τ2 * (l - (1 - φ / (2 * τ2))) ^ 2 := by
      field_simp
      ring
    nlinarith [sq_nonneg (l - (1 - φ / (2 * τ2)))]
  · field_simp
    ring

/-- **Corollary 2, the reversal.** For a positive floor the minimiser is below
one and its value below the value `φ` of the exact generator. -/
theorem underdispersion_lt {φ τ2 : ℝ} (hτ : 0 < τ2) (hφ : 0 < φ) :
    1 - φ / (2 * τ2) < 1 ∧
      (1 - φ / (2 * τ2)) * φ + (1 - (1 - φ / (2 * τ2))) ^ 2 * τ2 < 1 * φ + (1 - 1) ^ 2 * τ2 := by
  constructor
  · have : 0 < φ / (2 * τ2) := by positivity
    linarith
  · rw [(underdispersion_min hτ 1).2]
    have : 0 < φ / (4 * τ2) := by positivity
    nlinarith

/-- **The minimum expected Wasserstein estimator over the dilations.** The
criterion `λ a + (1 - λ) A + λ(λ - 1) τ²` is minimised at
`1 - (a + τ² - A) / (2 τ²)`, which is below one exactly when `a > A - τ²`. -/
theorem mew_minimiser {a A τ2 : ℝ} (hτ : 0 < τ2) (l : ℝ) :
    let lstar := 1 - (a + τ2 - A) / (2 * τ2)
    (lstar * a + (1 - lstar) * A + lstar * (lstar - 1) * τ2
        ≤ l * a + (1 - l) * A + l * (l - 1) * τ2) ∧ (lstar < 1 ↔ A - τ2 < a) := by
  intro lstar
  constructor
  · have key : l * a + (1 - l) * A + l * (l - 1) * τ2
        - (lstar * a + (1 - lstar) * A + lstar * (lstar - 1) * τ2) = τ2 * (l - lstar) ^ 2 := by
      simp only [lstar]
      field_simp
      ring
    nlinarith [sq_nonneg (l - lstar)]
  · simp only [lstar]
    rw [sub_lt_self_iff, div_pos_iff_of_pos_right (by linarith)]
    constructor <;> intro h <;> linarith

/-! ## Proposition 4: moments of a translated generator -/

section Translation

variable {Ω : Type*} [Expectation ℝ Ω]

/-- The cross term `L = ⟨v, x̄ - ȳ⟩` written over the sample points. -/
noncomputable def crossL {n : ℕ} (v : E) (x y : Fin n → E) : ℝ :=
  (1 / (n : ℝ)) * ∑ i, (⟪v, x i⟫_ℝ - ⟪v, y i⟫_ℝ)

theorem crossL_eq_inner_mean {n : ℕ} (v : E) (x y : Fin n → E) :
    crossL v x y = ⟪v, (1 / (n : ℝ)) • ∑ i, x i - (1 / (n : ℝ)) • ∑ i, y i⟫_ℝ := by
  unfold crossL
  rw [inner_sub_right, real_inner_smul_right, real_inner_smul_right, inner_sum, inner_sum,
    ← mul_sub, Finset.sum_sub_distrib]

/-- The translation identity: `D²(X, Y + v) = D²(X, Y) + ‖v‖² - 2 L`. -/
theorem D2_translate {n : ℕ} (hn : 0 < n) (x y : Fin n → E) (v : E) :
    D2 x (fun i => y i + v) = D2 x y + (‖v‖ ^ 2 + -(2 * crossL v x y)) := by
  have hnr : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have e : (fun i => y i + v) = (fun i => aff 0 v 1 (y i)) := by
    funext i
    unfold aff
    rw [one_smul, sub_zero, zero_add, add_comm]
  rw [e]
  unfold D2
  rw [mincost_aff zero_le_one, one_mul]
  unfold affK bx cy crossL
  simp only [sub_zero, sub_self, zero_mul, one_mul, mul_one, zero_add, add_zero]
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, ← Finset.mul_sum, ← Finset.mul_sum, Finset.sum_sub_distrib]
  field_simp
  ring

/-- The plug-in distance is symmetric, so it is unchanged by exchanging the
two samples; the cross term changes sign. -/
theorem crossL_swap {n : ℕ} (v : E) (x y : Fin n → E) : crossL v y x = -crossL v x y := by
  unfold crossL
  rw [← mul_neg, ← Finset.sum_neg_distrib]
  congr 1
  refine Finset.sum_congr rfl (fun i _ => ?_)
  ring

/-- **Proposition 4.** Let an exchange `s` of the two samples preserve
expectations (as for independent samples of one law), and let the centred
projections `aᵢ = ⟨v, Xᵢ - m⟩`, `bᵢ = ⟨v, Yᵢ - m⟩` be pairwise orthogonal
with second moment `v'Σv` (as for independent points with covariance `Σ`).
Then `E D²_v = E D²_0 + ‖v‖²` and `Var D²_v = Var D²_0 + 8 v'Σv / n`. -/
theorem translation_mean_var {n : ℕ} (hn : 0 < n) (X Y : Ω → Fin n → E) (v m : E)
    (s : Ω → Ω) (hs : ∀ f : Ω → ℝ, Expect.E (fun ω => f (s ω)) = Expect.E f)
    (hXs : ∀ ω, X (s ω) = Y ω) (hYs : ∀ ω, Y (s ω) = X ω) {vSv : ℝ}
    (haa : ∀ i j, i ≠ j →
      Expect.E (fun ω => ⟪v, X ω i - m⟫_ℝ * ⟪v, X ω j - m⟫_ℝ) = 0)
    (hbb : ∀ i j, i ≠ j →
      Expect.E (fun ω => ⟪v, Y ω i - m⟫_ℝ * ⟪v, Y ω j - m⟫_ℝ) = 0)
    (hab : ∀ i j, Expect.E (fun ω => ⟪v, X ω i - m⟫_ℝ * ⟪v, Y ω j - m⟫_ℝ) = 0)
    (ha2 : ∀ i, Expect.E (fun ω => ⟪v, X ω i - m⟫_ℝ ^ 2) = vSv)
    (hb2 : ∀ i, Expect.E (fun ω => ⟪v, Y ω i - m⟫_ℝ ^ 2) = vSv) :
    Expect.E (fun ω => D2 (X ω) (fun i => Y ω i + v))
        = Expect.E (fun ω => D2 (X ω) (Y ω)) + ‖v‖ ^ 2 ∧
      var (fun ω => D2 (X ω) (fun i => Y ω i + v))
        = var (fun ω => D2 (X ω) (Y ω)) + 8 * vSv / n := by
  have hnr : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  set S : Ω → ℝ := fun ω => D2 (X ω) (Y ω) with hS
  set L : Ω → ℝ := fun ω => crossL v (X ω) (Y ω) with hL
  have hSs : ∀ ω, S (s ω) = S ω := fun ω => by
    simp only [hS, hXs, hYs]
    exact D2_comm _ _
  have hLs : ∀ ω, L (s ω) = -L ω := fun ω => by
    simp only [hL, hXs, hYs]
    exact crossL_swap v _ _
  -- the antisymmetry results of the core
  have hL0 : Expect.E L = 0 := Moments.antisym_mean_zero s hs L hLs
  have hSL : Expect.E (fun ω => S ω * L ω) = 0 := Moments.sym_antisym_product s hs S L hSs hLs
  have hpt : ∀ ω, D2 (X ω) (fun i => Y ω i + v) = S ω + (‖v‖ ^ 2 + -(2 * L ω)) :=
    fun ω => D2_translate hn _ _ v
  -- the second moment of the cross term
  have hL2 : Expect.E (fun ω => L ω ^ 2) = 2 * vSv / n := by
    classical
    set z : Fin n → Ω → ℝ := fun i ω => ⟪v, X ω i - m⟫_ℝ - ⟪v, Y ω i - m⟫_ℝ with hz
    have hLz : ∀ ω, L ω ^ 2 = (1 / (n : ℝ)) ^ 2 * (∑ i, z i ω) ^ 2 := by
      intro ω
      simp only [hL, crossL, hz, inner_sub_right]
      rw [mul_pow]
      congr 2
      refine Finset.sum_congr rfl (fun i _ => ?_)
      ring
    have horth : ∀ i j, i ≠ j → Expect.E (fun ω => z i ω * z j ω) = 0 := by
      intro i j hij
      have : ∀ ω, z i ω * z j ω = ⟪v, X ω i - m⟫_ℝ * ⟪v, X ω j - m⟫_ℝ
          + (-(⟪v, X ω i - m⟫_ℝ * ⟪v, Y ω j - m⟫_ℝ)
            + (-(⟪v, X ω j - m⟫_ℝ * ⟪v, Y ω i - m⟫_ℝ)
              + ⟪v, Y ω i - m⟫_ℝ * ⟪v, Y ω j - m⟫_ℝ)) := fun ω => by
        simp only [hz]; ring
      rw [E_congr this, E_add, E_add, E_add, E_neg, E_neg, haa i j hij, hab i j, hab j i,
        hbb i j hij]
      ring
    have hz2 : ∀ i, Expect.E (fun ω => z i ω ^ 2) = 2 * vSv := by
      intro i
      have : ∀ ω, z i ω ^ 2 = ⟪v, X ω i - m⟫_ℝ ^ 2
          + (-(2 * (⟪v, X ω i - m⟫_ℝ * ⟪v, Y ω i - m⟫_ℝ)) + ⟪v, Y ω i - m⟫_ℝ ^ 2) :=
        fun ω => by simp only [hz]; ring
      rw [E_congr this, E_add, E_add, E_neg, E_mul_left, ha2, hab, hb2]
      ring
    rw [E_congr hLz, E_mul_left, E_sq_sum_orth z horth]
    simp only [hz2, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
    ring
  have hmean : Expect.E (fun ω => D2 (X ω) (fun i => Y ω i + v)) = Expect.E S + ‖v‖ ^ 2 := by
    rw [E_congr hpt, E_add, E_add, E_const, E_neg, E_mul_left, hL0]
    ring
  refine ⟨hmean, ?_⟩
  unfold var
  rw [hmean]
  have hpt2 : ∀ ω, (D2 (X ω) (fun i => Y ω i + v) - (Expect.E S + ‖v‖ ^ 2)) ^ 2
      = (S ω - Expect.E S) ^ 2 + (-(4 * (S ω * L ω)) + (4 * Expect.E S * L ω
        + 4 * L ω ^ 2)) := by
    intro ω
    rw [hpt ω]
    ring
  rw [E_congr hpt2, E_add, E_add, E_add, E_neg, E_mul_left, E_mul_left, E_mul_left, hSL, hL0,
    hL2]
  ring

end Translation

end Family
end CertgenBridge
