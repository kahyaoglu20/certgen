import BridgeBracket
import BridgeFamily

/-!
# The debiased score and the skill (Definition 3, §6.1)

The debiased squared distance of a generator `Q` at size `n` is
`δ̂²(P, Q) = D²(X, Y) - (φ₂,P φ₂,Q)^{1/2}`, and its skill relative to a
reference generator `B` is `S_B(Q) = 1 - δ̂²(P, Q) / δ̂²(P, B)`. This file
proves what §6.1 asserts about the two.

* **Endpoints and order** (`skill_reference`, `skill_exact`,
  `skill_le_skill_iff`, `skill_gt_one`): the reference scores `0`, a
  generator with score `0` scores `1`, the skill orders generators by their
  scores, and a negative score puts a generator beyond the data law.
* **The constant reference** (`debiased_zero_floor`): a generator with zero
  floor, such as the constant generator T0, has debiased score `D²` itself.
* **Exactness on the family** (`expected_debiased_eq_w2sq`): for
  `Q = T#P` with `T y = m + v + λ (y - m)`, `λ ≥ 0`, the debiased score with
  the expected plug-in distance and the two floors equals `W₂²(P, Q)` at
  every size `n`; the skill of two family members, computed from these
  expected scores, is `1 - W₂²(P, Q) / W₂²(P, B)` at every size
  (`skill_family`).
* **Off the family** (`skill_tendsto`, `skill_tendsto_w2`): when the floors
  vanish and the bracket of Proposition 5 holds, the skill of the targets of
  Proposition 6 tends to `1 - W₂²(P, Q) / W₂²(P, B)`.
* **The one-sided correction rewards under-dispersion**
  (`one_sided_bias`, `one_sided_neg`): subtracting the data law's floor only
  leaves a bias `-(1 - λ) φ₂,P(n)`, and a contraction with
  `(1 - λ) τ² < φ₂,P(n)` has a negative expected score, hence a skill above
  that of the data law. This is the mechanism behind the one-sided column of
  the paper's Table 4.

The expectation of a ratio is not the ratio of expectations: the skill
statements are about the skill computed from expected scores (the targets),
which is what the paper calls the skill of a generator at size `n`.
-/

open scoped InnerProductSpace
open Filter Topology

namespace CertgenBridge
namespace Skill

open Certgen CertgenBridge.Expect CertgenBridge.Assignment CertgenBridge.Bracket
  CertgenBridge.Family

/-- The debiased squared distance `D² - (φ_P φ_Q)^{1/2}` of Definition 3. -/
noncomputable def debiased (D2 φP φQ : ℝ) : ℝ := D2 - √(φP * φQ)

/-- The skill `1 - δ_Q / δ_B` of a score `δ_Q` relative to a reference score
`δ_B` (Definition 3). -/
noncomputable def skill (δQ δB : ℝ) : ℝ := 1 - δQ / δB

/-! ## Endpoints and order -/

/-- The reference generator has skill `0`. -/
theorem skill_reference {δB : ℝ} (h : δB ≠ 0) : skill δB δB = 0 := by
  unfold skill
  rw [div_self h]
  ring

/-- A generator with score `0`, the data law itself on the family, has
skill `1`. -/
theorem skill_exact (δB : ℝ) : skill 0 δB = 1 := by
  unfold skill
  simp

/-- Against a reference with positive score, the skill orders generators by
their scores: a smaller score is a larger skill. -/
theorem skill_le_skill_iff {δ1 δ2 δB : ℝ} (hB : 0 < δB) :
    skill δ1 δB ≤ skill δ2 δB ↔ δ2 ≤ δ1 := by
  unfold skill
  rw [sub_le_sub_iff_left, div_le_div_iff_of_pos_right hB]

/-- A negative score places a generator beyond the data law: its skill
exceeds `1`. -/
theorem skill_gt_one {δQ δB : ℝ} (hQ : δQ < 0) (hB : 0 < δB) : 1 < skill δQ δB := by
  unfold skill
  have : δQ / δB < 0 := div_neg_of_neg_of_pos hQ hB
  linarith

/-- A generator with zero floor (the constant generator T0) has debiased
score equal to its plug-in distance. -/
theorem debiased_zero_floor (D2 φP : ℝ) : debiased D2 φP 0 = D2 := by
  unfold debiased
  simp

/-! ## Exactness on the scalar-affine family -/

section Family

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {Ω : Type*} [Expectation ℝ Ω]

/-- The debiased score of the bias and floors of Corollary 1 is `W₂²`. -/
theorem debiased_family {l φ W : ℝ} (hl : 0 ≤ l) (hφ : 0 ≤ φ) :
    debiased (W + l * φ) φ (l ^ 2 * φ) = W :=
  geometric_correction hl hφ

/-- **Definition 3 is exact on the family.** Let `X`, `Y`, `Y'` be samples of
size `n` whose points have law `P` (only their means and spreads enter), with
`E D²(Y, Y') = E D²(X, Y)`, and let `T y = m + v + λ (y - m)` with `m` the
mean of `P` and `λ ≥ 0`. Then the debiased score computed from the expected
plug-in distance `E D²(X, TY)` and the expected floors `E D²(X, Y)` and
`E D²(TY, TY')` is `W₂²(P, T#P)`, at every size. -/
theorem expected_debiased_eq_w2sq {n : ℕ} (hn : 0 < n) (P : Law E) {m : E}
    (hm : ∀ w : E, P.E (fun y => ⟪w, y - m⟫_ℝ) = 0)
    (X Y Y' : Ω → Fin n → E)
    (hX : ∀ i (f : E → ℝ), Expect.E (fun ω => f (X ω i)) = P.E f)
    (hY : ∀ i (f : E → ℝ), Expect.E (fun ω => f (Y ω i)) = P.E f)
    (hfloor : Expect.E (fun ω => D2 (Y ω) (Y' ω)) = Expect.E (fun ω => D2 (X ω) (Y ω)))
    (v : E) {l : ℝ} (hl : 0 ≤ l) :
    debiased (Expect.E (fun ω => D2 (X ω) (fun i => aff m v l (Y ω i))))
        (Expect.E (fun ω => D2 (X ω) (Y ω)))
        (Expect.E (fun ω => D2 (fun i => aff m v l (Y ω i)) (fun i => aff m v l (Y' ω i))))
      = w2sq P (push (aff m v l) P) := by
  have hXm : ∀ i, HasMean (fun ω => X ω i) m := fun i w => (hX i _).trans (hm w)
  have hYm : ∀ i, HasMean (fun ω => Y ω i) m := fun i w => (hY i _).trans (hm w)
  have hXs : ∀ i, spread (fun ω => X ω i) m = P.E (fun y => ‖y - m‖ ^ 2) :=
    fun i => hX i (fun y => ‖y - m‖ ^ 2)
  have hYs : ∀ i, spread (fun ω => Y ω i) m = P.E (fun y => ‖y - m‖ ^ 2) :=
    fun i => hY i (fun y => ‖y - m‖ ^ 2)
  have hφ : 0 ≤ Expect.E (fun ω => D2 (X ω) (Y ω)) := E_nonneg (fun ω => D2_nonneg _ _)
  rw [E_D2_family hn X Y hXm hYm hXs hYs v hl, E_D2_family_floor, hfloor,
    w2sq_family P hm v hl, add_comm]
  exact debiased_family hl hφ

/-- **The skill is exact on the family, at every size.** For two members
`Q = T#P` and `B = T'#P` of the family, the skill computed from the expected
debiased scores of `Q` and `B` is the skill computed from `W₂²(P, Q)` and
`W₂²(P, B)`, whatever the size `n`. -/
theorem skill_family {n : ℕ} (hn : 0 < n) (P : Law E) {m : E}
    (hm : ∀ w : E, P.E (fun y => ⟪w, y - m⟫_ℝ) = 0)
    (X Y Y' : Ω → Fin n → E)
    (hX : ∀ i (f : E → ℝ), Expect.E (fun ω => f (X ω i)) = P.E f)
    (hY : ∀ i (f : E → ℝ), Expect.E (fun ω => f (Y ω i)) = P.E f)
    (hfloor : Expect.E (fun ω => D2 (Y ω) (Y' ω)) = Expect.E (fun ω => D2 (X ω) (Y ω)))
    (v v' : E) {l l' : ℝ} (hl : 0 ≤ l) (hl' : 0 ≤ l') :
    skill
        (debiased (Expect.E (fun ω => D2 (X ω) (fun i => aff m v l (Y ω i))))
          (Expect.E (fun ω => D2 (X ω) (Y ω)))
          (Expect.E (fun ω => D2 (fun i => aff m v l (Y ω i))
            (fun i => aff m v l (Y' ω i)))))
        (debiased (Expect.E (fun ω => D2 (X ω) (fun i => aff m v' l' (Y ω i))))
          (Expect.E (fun ω => D2 (X ω) (Y ω)))
          (Expect.E (fun ω => D2 (fun i => aff m v' l' (Y ω i))
            (fun i => aff m v' l' (Y' ω i)))))
      = skill (w2sq P (push (aff m v l) P)) (w2sq P (push (aff m v' l') P)) := by
  rw [expected_debiased_eq_w2sq hn P hm X Y Y' hX hY hfloor v hl,
    expected_debiased_eq_w2sq hn P hm X Y Y' hX hY hfloor v' hl']

end Family

/-! ## Off the family: the limit -/

/-- The skill of converging scores converges to the skill of the limits,
provided the reference's limit is not zero. -/
theorem skill_tendsto {θQ θB : ℕ → ℝ} {WQ WB : ℝ}
    (hQ : Tendsto θQ atTop (𝓝 WQ)) (hB : Tendsto θB atTop (𝓝 WB)) (hWB : WB ≠ 0) :
    Tendsto (fun k => skill (θQ k) (θB k)) atTop (𝓝 (skill WQ WB)) := by
  unfold skill
  exact tendsto_const_nhds.sub (hQ.div hB hWB)

/-- **The skill of the targets tends to the skill of `W₂²`.** If the bracket
of Proposition 5 holds at every size for `Q` and for the reference `B`, and
all floors tend to zero, then the skill computed from the targets
`θ_n = E D² - (φ₂,P φ₂,Q)^{1/2}` of Proposition 6 tends to
`1 - W₂²(P, Q) / W₂²(P, B)`, for `W₂(P, B) ≠ 0`. -/
theorem skill_tendsto_w2 {WQ WB : ℝ} {mQ mB φP φQ φB : ℕ → ℝ}
    (hupQ : ∀ k, WQ ^ 2 ≤ mQ k) (hlowQ : ∀ k, √(mQ k) ≤ WQ + (√(φP k) + √(φQ k)))
    (hupB : ∀ k, WB ^ 2 ≤ mB k) (hlowB : ∀ k, √(mB k) ≤ WB + (√(φP k) + √(φB k)))
    (hP : Tendsto φP atTop (𝓝 0)) (hQ : Tendsto φQ atTop (𝓝 0))
    (hB : Tendsto φB atTop (𝓝 0)) (hWB : WB ≠ 0) :
    Tendsto (fun k => skill (debiased (mQ k) (φP k) (φQ k)) (debiased (mB k) (φP k) (φB k)))
      atTop (𝓝 (skill (WQ ^ 2) (WB ^ 2))) :=
  skill_tendsto (target_tendsto hupQ hlowQ hP hQ) (target_tendsto hupB hlowB hP hB)
    (pow_ne_zero 2 hWB)

/-! ## The one-sided correction rewards under-dispersion -/

/-- On the family, subtracting the data law's floor only leaves the bias
`-(1 - λ) φ₂,P(n)`: it favours contractions (`λ < 1`). -/
theorem one_sided_bias (l φ W : ℝ) : (W + l * φ) - φ = W - (1 - l) * φ := by
  ring

/-- **A contraction is placed beyond the data law.** For a dilation without
translation, `W₂² = (1 - λ)² τ²`; when `λ < 1` and `(1 - λ) τ² < φ₂,P(n)` the
one-sided score is negative, so the contraction's skill exceeds that of the
data law (`skill_gt_one`). -/
theorem one_sided_neg {l φ τ2 : ℝ} (hl : l < 1) (h : (1 - l) * τ2 < φ) :
    ((1 - l) ^ 2 * τ2 + l * φ) - φ < 0 := by
  have h1 : 0 < 1 - l := by linarith
  have : (1 - l) ^ 2 * τ2 + l * φ - φ = (1 - l) * ((1 - l) * τ2 - φ) := by ring
  rw [this]
  exact mul_neg_of_pos_of_neg h1 (by linarith)

end Skill
end CertgenBridge
