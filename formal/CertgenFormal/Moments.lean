import CertgenFormal.Probability
import CertgenFormal.DivField

/-
# Moments of a translated generator: the vanishing covariance

For a generator that translates the data law, `Q = P(· - v)`, the squared
plug-in distance between a reference sample `X` and a generated sample
`Y + v`, with `Y` an independent sample of `P` of the same size, is

    D² = D0² + |v|² - 2 L,      D0² = D²(X, Y),  L = ⟨v, x̄ - ȳ⟩,

the scalar-affine identity at `λ = 1` (`bridge/BridgeAffine.lean`). The two
samples enter `D0²` symmetrically and `L` antisymmetrically, and exchanging
them preserves their joint law. In the expectation interface of
`Probability.lean` these three facts give

    E L = 0,   E[D0² · L] = 0,
    E D² = E D0² + |v|²,      Var D² = Var D0² + 4 E L²   (`translation_moments`).

The covariance of `D0²` and `L` vanishes by antisymmetry alone, with no
assumption on the law of `D0²`. Since `E L² = Var L = 2 v'Σv / n` for
independent samples of a law with covariance `Σ`, the variance is
`Var D0² + 8 v'Σv / n`; that last computation (the variance of a difference
of two independent sample means) is not formalised.

The exchange is a map `s : Ω → Ω` that preserves expectations,
`E (f ∘ s) = E f` for every `f`; it need not be an involution.
-/

namespace Certgen

namespace Moments

open LinOrdField LinOrdFieldDiv Expectation ExpectationOps

universe u v

variable {α : Type u} {Ω : Type v} [LinOrdFieldDiv α] [Expectation α Ω]

/-! ## Algebra -/

omit [LinOrdFieldDiv α] in
theorem two_ne_zero' [LinOrdFieldDiv α] : (1 : α) + 1 ≠ (0 : α) :=
  ne_zero_of_pos (add_pos zero_lt_one zero_lt_one)

/-- `x + x = 0` forces `x = 0` in an ordered field. -/
theorem eq_zero_of_add_self {x : α} (h : x + x = (0 : α)) : x = (0 : α) := by
  have h2 : ((1 : α) + 1) * x = ((1 : α) + 1) * 0 := by
    rw [two_mul, mul_zero]
    exact h
  exact mul_right_cancel' two_ne_zero' h2

/-- `(p - k q)² = p² - k pq - k pq + k (k q²)`, with the two cross terms
kept apart so that no identity specific to `k = 2` is needed. -/
theorem sq_sub_smul (p q k : α) :
    (p + -(k * q)) * (p + -(k * q))
      = p * p + (-(k * (p * q)) + -(k * (p * q))) + k * (k * (q * q)) := by
  have e1 : p * -(k * q) = -(k * (p * q)) := by
    rw [neg_mul_right, ← mul_assoc, mul_comm p k, mul_assoc]
  have e2 : -(k * q) * p = -(k * (p * q)) := by
    rw [neg_mul, mul_assoc, mul_comm q p]
  have e3 : -(k * q) * -(k * q) = k * (k * (q * q)) := by
    rw [neg_mul, neg_mul_right, neg_neg, mul_assoc, ← mul_assoc q k q, mul_comm q k,
      mul_assoc]
  rw [distrib_right, distrib, distrib, e1, e2, e3, ← add_assoc (p * p + -(k * (p * q))),
    add_assoc (p * p)]

/-- Cancelling a constant added to a statistic and to its mean. -/
theorem shift_cancel (a b c d : α) : (a + c + b) - (d + c) = (a - d) + b := by
  calc (a + c + b) - (d + c) = (a + c + b) + (-d + -c) := by rw [sub_eq, neg_add_dist]
    _ = (a + b + c) + (-c + -d) := by
        rw [add_assoc a c b, add_comm c b, ← add_assoc a b c, add_comm (-d) (-c)]
    _ = (a + b) + ((c + -c) + -d) := by rw [add_assoc (a + b) c, ← add_assoc c (-c) (-d)]
    _ = (a + b) + -d := by rw [add_neg', zero_add]
    _ = (a - d) + b := by rw [add_assoc, add_comm b (-d), ← add_assoc, ← sub_eq]

/-! ## Antisymmetry -/

/-- The expectation of a statistic that changes sign under a law-preserving
exchange vanishes. -/
theorem antisym_mean_zero (s : Ω → Ω) (hs : ∀ f : Ω → α, E (fun ω => f (s ω)) = E f)
    (L : Ω → α) (hL : ∀ ω, L (s ω) = -L ω) : E L = (0 : α) := by
  have h1 : E L = E (fun ω => -L ω) := by
    rw [← hs L]
    congr 1
    funext ω
    exact hL ω
  rw [E_neg] at h1
  apply eq_zero_of_add_self
  calc E L + E L = -E L + E L := by rw [← h1]
    _ = (0 : α) := neg_add (E L)

/-- **The covariance of a symmetric and an antisymmetric statistic
vanishes**: `E[S · L] = 0`, whatever the law of `S`. -/
theorem sym_antisym_product (s : Ω → Ω) (hs : ∀ f : Ω → α, E (fun ω => f (s ω)) = E f)
    (S L : Ω → α) (hS : ∀ ω, S (s ω) = S ω) (hL : ∀ ω, L (s ω) = -L ω) :
    E (fun ω => S ω * L ω) = (0 : α) :=
  antisym_mean_zero s hs (fun ω => S ω * L ω)
    (fun ω => by
      show S (s ω) * L (s ω) = -(S ω * L ω)
      rw [hS ω, hL ω, neg_mul_right])

/-! ## Mean and variance of the translated distance -/

/-- The variance `E (f - E f)²`. -/
noncomputable def var (f : Ω → α) : α := E (fun ω => (f ω - E f) * (f ω - E f))

/-- **Moments of a translated generator.** With `D² = S + c - 2 L`, `S`
symmetric and `L` antisymmetric under a law-preserving exchange of the two
samples and `c = |v|²` a constant:

* `E D² = E S + c`: the mean grows by the squared shift, exactly;
* `Var D² = Var S + 4 E L²`: the variance grows by four times the second
  moment of `L`, with no covariance term. -/
theorem translation_moments (s : Ω → Ω) (hs : ∀ f : Ω → α, E (fun ω => f (s ω)) = E f)
    (S L : Ω → α) (c : α) (hS : ∀ ω, S (s ω) = S ω) (hL : ∀ ω, L (s ω) = -L ω) :
    E (fun ω => S ω + c + -(((1 : α) + 1) * L ω)) = E S + c ∧
    var (fun ω => S ω + c + -(((1 : α) + 1) * L ω))
      = var S + ((1 : α) + 1) * (((1 : α) + 1) * E (fun ω => L ω * L ω)) := by
  have hL0 := antisym_mean_zero s hs L hL
  have hSL := sym_antisym_product s hs S L hS hL
  have hmean : E (fun ω => S ω + c + -(((1 : α) + 1) * L ω)) = E S + c := by
    rw [add (f := fun ω => S ω + c) (g := fun ω => -(((1 : α) + 1) * L ω)),
      add (f := S) (g := fun _ => c), const, E_neg, smul, hL0, mul_zero, neg_zero,
      add_zero']
  refine ⟨hmean, ?_⟩
  unfold var
  rw [hmean]
  have hpt : ∀ ω, (S ω + c + -(((1 : α) + 1) * L ω)) - (E S + c)
      = (S ω - E S) + -(((1 : α) + 1) * L ω) :=
    fun ω => shift_cancel (S ω) (-(((1 : α) + 1) * L ω)) c (E S)
  have hexp : (fun ω => ((S ω + c + -(((1 : α) + 1) * L ω)) - (E S + c))
        * ((S ω + c + -(((1 : α) + 1) * L ω)) - (E S + c)))
      = (fun ω => (S ω - E S) * (S ω - E S)
          + (-(((1 : α) + 1) * ((S ω - E S) * L ω)) + -(((1 : α) + 1) * ((S ω - E S) * L ω)))
          + ((1 : α) + 1) * (((1 : α) + 1) * (L ω * L ω))) := by
    funext ω
    rw [hpt ω, sq_sub_smul]
  rw [hexp]
  -- the cross term: E[(S - E S) L] = E[S L] - E S · E L = 0
  have hcross : E (fun ω => (S ω - E S) * L ω) = (0 : α) := by
    have e : (fun ω => (S ω - E S) * L ω) = (fun ω => S ω * L ω + -(E S * L ω)) := by
      funext ω
      rw [sub_eq, distrib_right, neg_mul]
    rw [e, add (f := fun ω => S ω * L ω) (g := fun ω => -(E S * L ω)), E_neg, smul, hSL,
      hL0, mul_zero, neg_zero, add_zero']
  rw [add (f := fun ω => (S ω - E S) * (S ω - E S)
          + (-(((1 : α) + 1) * ((S ω - E S) * L ω)) + -(((1 : α) + 1) * ((S ω - E S) * L ω))))
        (g := fun ω => ((1 : α) + 1) * (((1 : α) + 1) * (L ω * L ω))),
      add (f := fun ω => (S ω - E S) * (S ω - E S))
        (g := fun ω => -(((1 : α) + 1) * ((S ω - E S) * L ω))
          + -(((1 : α) + 1) * ((S ω - E S) * L ω))),
      add (f := fun ω => -(((1 : α) + 1) * ((S ω - E S) * L ω)))
        (g := fun ω => -(((1 : α) + 1) * ((S ω - E S) * L ω))),
      E_neg, smul, hcross, mul_zero, neg_zero, add_zero', add_zero',
      smul, smul]

end Moments
end Certgen
