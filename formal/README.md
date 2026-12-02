# CertgenFormal

Lean 4 proofs of the formal statements of *How Many Samples Does a
Generative Evaluation Need?*. The main development has no dependencies and
builds on Lean 4.15.0 without warnings; `bridge/` is a separate project that
instantiates it over the real numbers of Mathlib v4.15.0 and proves the
results that need real analysis or Mathlib's measure theory.

The manuscript contains two kinds of claim: theorems, which follow from
stated hypotheses, and measurements (rejection rates, coverages, powers,
fitted exponents, tightness ratios), which no proof assistant can establish.
`CertgenFormal/Boundary.lean` states the boundary between the two and lists
every measured quantity that is deliberately not formalised.

## What is proved

| manuscript | result | file | assumed; not formalised |
| --- | --- | --- | --- |
| Proposition 1 | a discrepancy between distinct objects is positive; an unbiased estimator of a discrepancy that vanishes on the diagonal takes negative values | `Discrepancy.lean` | metric laws; that two samples of an atomless law coincide with probability zero |
| Proposition 2 | the scalar-affine identity for every assignment; the optimal assignment is invariant; the minimum transforms affinely; the translation identity | `bridge/BridgeAffine.lean` | R^d with squared Euclidean cost |
| Proposition 3 | under a law-preserving exchange of the two samples, the antisymmetric cross term has mean zero and is uncorrelated with the symmetric distance; mean and variance of the translated distance | `Moments.lean` | expectation interface; the value Var L = 2 v'Σv/n |
| Proposition 5 | the pooled permutation p-values are exact for an exchangeable vector of statistics, in the code's form (1 + #{b : T_b ≥ T_0})/(B + 1); a general version for invariance under a family of index permutations | `Exchangeable.lean` | expectation interface; that random permutations of an exchangeable pool give an exchangeable vector (Hemerik and Goeman, 2018) |
| Section 4.1 | the counting lemma of Monte Carlo p-values; the floor 1/(B + 1); B ≥ 19 before p ≤ 0.05 is attainable | `MonteCarlo.lean` | ordered field with division |
| Section 5.1 | the power algebra of the minimum detectable difference; fifty-percent power of the two-standard-deviation rule; the severity bounds; models of the quantile interface by the standard Gaussian, logistic and uniform laws | `Quantile.lean`, `Severity.lean`, `bridge/Bridge.lean`, `bridge/BridgeGaussian.lean` | a symmetric distribution function whose quantile inverts it and is monotone on (0, 1) |
| Proposition 9 | sensitivity of the prescription, as identities in log coordinates; the sizing interface returns a value only for an admissible profile | `Sizing.lean`, `Gate.lean` | ordered field |
| Proposition 10 | a certificate whose statistical term exceeds the data scale is no better than the constant baseline; the two-sample surrogate bounds the statistical term only up to a factor of two | `Vacuity.lean`, `Probability.lean` | ordered field, metric laws; the bound E S² ≤ φ₂(N) |
| Lemma 1, Proposition 11 | the pushforward of a coupling is a coupling; the plan-pullback bound for any bijection; its comparison with the Lipschitz bound | `Population.lean`, `Pullback.lean` | none |
| Section 6.1 | the mean is the optimal constant generator; no detector separates equal laws | `Probability.lean` | expectation interface |
| Section 3.7 | between two uniform empirical measures of equal size the transport problem is solved by an assignment (Birkhoff's theorem from Mathlib) | `Kantorovich.lean`, `bridge/BridgeKantorovich.lean` | none beyond Mathlib |
| Section 5.3 | endpoint propagation and width growth of the prescription interval | `Interval.lean` | ordered field |

`Skill.lean` and `Analysis.lean` prove properties of the distance-scale
skill score of release 3.3 (scale invariance, monotonicity, its limits as
the floor vanishes); the score of version 4.0.0 is on the squared scale, and
these results are kept but not used. In the Mathlib-free core the
Kantorovich result is proved conditionally on the integral-optimum property
`HasIntegralOptimum`, which the bridge proves over `Real` for every ground
cost.

## The trusted base

| class | file | laws |
| --- | --- | --- |
| `LinOrdField` | `Order.lean` | 17: a nontrivial linearly ordered field without division |
| `LinOrdFieldDiv` | `DivField.lean` | 2 more: inversion and its cancellation |
| `Discrepancy` | `Discrepancy.lean` | 4: the metric laws |
| `Expectation` | `Probability.lean` | 4: monotonicity, additivity, constants, scalar homogeneity |
| `SymCdf` | `Quantile.lean` | 8: a symmetric distribution function with a quantile that inverts it and is monotone on (0, 1) |
| `HasSqrt` | `Severity.lean` | 3: non-negativity and squaring |
| `Analysis` | `Analysis.lean` | 3: positivity, monotonicity and unboundedness of powers |

The bridge discharges every interface over `Real`: `Real` models the
arithmetic base, every metric space gives a `Discrepancy`, `Real.sqrt`
models `HasSqrt`, finite weighted sums model `Expectation`, and `Real.rpow`
models `Analysis`. Three laws model `SymCdf`: the logistic law (the
instance), the uniform law on [−1, 1] with a clamped quantile, and the
standard Gaussian law of Mathlib (`gaussianReal 0 1`), whose quantile is the
left-continuous inverse of its distribution function. The quantile is
required to be monotone on the open unit interval only; laws with full
support, the Gaussian among them, have no finite quantile at 0 or 1.

## Axiom audit

`Boundary.lean` runs `#print axioms` on fifty-nine exported results of the
core and pins each output with `#guard_msgs`, and the bridge files pin their
own exported results in the same way, so a proof that used `sorry` or
acquired a new axiom fails the build. The pinned axiom sets are either
empty (Propositions 9 and 10, the plan-pullback results) or a subset of the
three standard axioms of classical reasoning in Lean, `propext`,
`Classical.choice` and `Quot.sound`; the classical ones enter through
decidability of order relations on an abstract field and through function
extensionality. No other axiom appears.

## Building

```bash
elan toolchain install leanprover/lean4:v4.15.0
lake build                      # the core: under a minute, no network
cd bridge && lake build         # the bridge: Mathlib v4.15.0 and its dependencies
```

`bridge/lake-manifest.json` pins Mathlib and every dependency to a commit.
`lake exe cache get` in `bridge/` downloads the compiled Mathlib instead of
building from source the modules the bridge imports.

`python tools/build_lean.py [--bridge-dir DIR]` builds the core in a
temporary copy and the bridge in DIR, a working copy of `formal/` prepared
once as above, and records the outcome in `results/lean_build.json` and
`results/lean_bridge_build.json`: the number of Lean warnings and a digest of
the sources without comments. `tests/test_formal.py` checks that the records
certify the current code.

## Layout

```text
CertgenFormal/
  Order.lean, DivField.lean       the arithmetic base
  Discrepancy.lean                metric base, Proposition 1, list sums
  Probability.lean                expectations, the factor-two bridge, the mean
  Moments.lean                    the vanishing covariance (Proposition 3)
  MonteCarlo.lean                 the counting lemma of Monte Carlo p-values
  Exchangeable.lean               exactness of the permutation test (Proposition 5)
  Quantile.lean, Severity.lean    power algebra and severity
  Sizing.lean, Gate.lean          the prescription and the admissibility rule
  Interval.lean                   the prescription interval
  Vacuity.lean                    the constant baseline (Proposition 10)
  Pullback.lean, Population.lean  Lemma 1, Proposition 11
  Kantorovich.lean                plans, matchings, the integral-optimum reduction
  Skill.lean, Analysis.lean       the release-3.3 skill score and its limits
  Boundary.lean                   the formalisation boundary and the axiom audit
bridge/
  Bridge.lean                     every interface over Real; logistic and uniform laws
  BridgeKantorovich.lean          the integral optimum over Real
  BridgeAffine.lean               the scalar-affine identity (Proposition 2)
  BridgeGaussian.lean             the standard Gaussian law as a model of SymCdf
```
