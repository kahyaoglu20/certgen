# CertgenFormal

Lean 4 proofs of the formal statements of *How Many Samples Does a
Generative Evaluation Need?* (release 5.2.0; Theorems 1 and 2
are not in the manuscript of `paper/`, which is that of release 5.1.0). There are two Lean projects:

* the **core**, `CertgenFormal/`, which has no dependencies and builds on
  Lean 4.15.0 from a trusted base of a few class declarations;
* the **bridge**, `bridge/`, which depends on Mathlib v4.15.0. It discharges
  the trusted base over the real numbers and proves the statements that
  need real analysis, inner product spaces, measure theory or Birkhoff's
  theorem.

`bridge/BridgePaper.lean` names every formal statement of the paper after
its number, for example `CertgenBridge.Paper.proposition_3` and
`CertgenBridge.Paper.corollary_1_distance`. Each name is an alias of the
theorem that proves the statement, and the hypotheses are those of that
theorem.

| project | pinned with `#guard_msgs` | warnings | `sorry` |
| --- | --- | --- | --- |
| core | 61 results | 0 | none |
| bridge | 106 named statements of the paper, in 19 modules | 0 | none |

The paper makes two kinds of claim:

* **theorems**, which follow from stated hypotheses;
* **measurements** (rejection rates, coverages, powers, fitted exponents,
  tightness ratios), which no proof assistant can establish.

`CertgenFormal/Boundary.lean` sets out the boundary between the two. It
lists what is proved, what is assumed, which theorems of the literature are
cited rather than proved, and which measured quantities are deliberately
not formalised.

## The statements of the paper

Names are in `CertgenBridge.Paper`; files are under `bridge/` unless they
start with `CertgenFormal/`.

| statement | Lean names | proved in | hypotheses; cited |
| --- | --- | --- | --- |
| §3.1, `D²(X, Y) = W₂²(μ_n, ν_n)` | `notation_D2_eq_w2sq` | `BridgeEmpirical.lean` | none: the infimum over all couplings of the two empirical laws equals the assignment value, repeated points allowed |
| Proposition 1 | `proposition_1_floor`, `proposition_1_sq_floor`, `proposition_1_self`, `proposition_1_unbiased`, `proposition_1_unbiased_finite` | `BridgeFloor.lean`, `BridgeBracket.lean`, `CertgenFormal/Discrepancy.lean` | an atomless probability measure on a normed space with a countable base (every `ℝ^p`), with the floors as Lebesgue integrals; for the second part, an integrable statistic with mean zero that is not almost surely constant |
| Proposition 2 | `proposition_2_identity`, `proposition_2_assignments`, `proposition_2_minimum` | `BridgeAssignment.lean` (and `BridgeAffine.lean` for `ℝ^d`) | any real inner product space; `λ ≥ 0`, and `λ > 0` for the optimal assignments |
| Proposition 3 | `proposition_3`, `proposition_3_general`, `proposition_3_size_two`, `proposition_3_dim_one`, `proposition_3_dim_one_cube`, `proposition_3_dim_one_cost` | `BridgeAssignment.lean` | `ℝ^p` with `p ≥ 2`, or any real inner product space of dimension at least two; samples of size two decide. In dimension one every non-decreasing map preserves every optimal assignment, and `y ↦ y³` is such a map that is not scalar-affine and does not transform the costs affinely |
| Corollary 1 | `corollary_1_distance`, `corollary_1_plugin`, `corollary_1_floor`, `corollary_1_geometric`, `corollary_1_arithmetic`, `corollary_1_one_sided`, `corollary_1_hedged` | `BridgeFamily.lean` | `λ ≥ 0`; only the means and spreads of the sample points enter. `W₂²(P, T#P)` is proved with a mean–spread bound (Cauchy–Schwarz), without Brenier's theorem. The one-sided corrections (the centred estimators of Papp and Sherlock) have biases `(λ − 1) φ₂,P` and `λ(1 − λ) φ₂,P`, the larger of which is `|1 − λ| min(1, λ) φ₂,P ≥ 0` |
| Corollary 2 | `corollary_2`, `corollary_2_reversal`, `corollary_2_mew` | `BridgeFamily.lean` | `τ² > 0` |
| Proposition 4 | `proposition_4`, `proposition_4_antisymmetry` | `BridgeFamily.lean`, `CertgenFormal/Moments.lean` | the exchange of the two samples preserves the law; the projections `⟨v, x_i − m⟩` are uncorrelated across points with second moment `v'Σv` |
| Proposition 5 | `proposition_5_upper`, `proposition_5_one_sample`, `proposition_5_lower` | `BridgeBracket.lean` | each point of a sample has the stated law (no independence needed for the upper bound); the lower bound takes the triangle inequality of `W₂` between general laws as a hypothesis (gluing lemma, cited) |
| Proposition 6 | `proposition_6_i`, `proposition_6_i_limit`, `proposition_6_ii`, `proposition_6_iii` | `BridgeBracket.lean` | the bracket of Proposition 5 |
| §3.8, the assignment problem | `section_3_8_assignment`, `section_3_8_couplings` | `BridgeKantorovich.lean`, `BridgeEmpirical.lean`, `CertgenFormal/Kantorovich.lean` | Birkhoff's theorem (Mathlib) |
| Theorem 1 (i), (ii) | `theorem_1_i`, `theorem_1_i_moved_point`, `theorem_1_ii` | `BridgeVariance.lean` | all sizes `n` and `m`; the Efron–Stein inequality for the joint sample and an independent copy (cited); a fresh copy of every point in place of the single draws `x'`, `y'` of the paper |
| Theorem 1 (iii) | `theorem_1_iii`, `theorem_1_iii_bounded`, `theorem_1_iii_spread`, `theorem_1_iii_rate`, `theorem_1_iii_order` | `BridgeNullGeometry.lean`, `BridgeNullRate.lean` | an explicit constant at every `n`, then the rate. Beyond (i): the mass of small balls and the factor of a contraction of the convex set (`Regular`, `Contracts`: volume computations from the bounds on the density) and the probability of the event that no small ball holds too few or too many sample points (`Count`: Chernoff's bound). These are proved by hand, outside the formal development |
| Proposition 7 | `proposition_7`, `proposition_7_lower` | `BridgePermutation.lean`, `CertgenFormal/Exchangeable.lean` | a finite group acts on the data and preserves its law; the `B` group elements are independent and uniform. The step of Hemerik and Goeman (2018) is proved |
| §4.1, the Monte Carlo budget | `MC.pUpCode_min`, `MC.n_rep_floor_19` (core) | `CertgenFormal/MonteCarlo.lean` | an ordered field with division |
| Proposition 8 | `proposition_8_level`, `proposition_8_power` | `BridgeDesign.lean` | Cantelli's inequality (proved); the variance bound of Proposition 4 |
| §4.2, the order of the MDS | `section_4_2_mds_order` | `BridgeDesign.lean` | `σ₀ = o(n^{-1/2})`, the case `P = Q` of the theorem of del Barrio and Loubes (cited); then `MDS = o(n^{-1/4})` |
| Proposition 9 (i) | `proposition_9`, `proposition_9_coverage`, `proposition_9_finite_step` | `BridgeBracket.lean` | the asymptotic normality of the statistic and the consistency of `σ̂`, as the statement assumes; the asymptotic level and coverage follow |
| Proposition 9 (ii) | `proposition_9_ii`, `proposition_9_ii_family`, `proposition_9_ii_floor_error` | `BridgeBracket.lean` | as (i), a correction that is exact in expectation (the scalar-affine family) and an error of the estimated floors that is `o_P(σ)`; an error `o(n^{-1/2})` in `L²` with `n σ² → s > 0` is |
| Proposition 9 (iii) | `proposition_9_iii`, `proposition_9_iii_coverage`, `proposition_9_iii_differences` | `BridgeConcentration.lean` | points in a set of diameter `R`; McDiarmid's inequality for the joint sample (cited). The bounded differences `R²/n` of `D²` are proved, and the level and coverage hold for every `n` |
| §5.1, the power algebra | `section_5_1_gaussian_power` | `BridgeGaussian.lean`, `CertgenFormal/Quantile.lean` | a symmetric distribution function whose quantile inverts it on `(0, 1)`; the Gaussian law is a model |
| Lemma 1 | `lemma_1_i`, `lemma_1_ii`, `lemma_1_ii_mean_square`, `lemma_1_iii`, `lemma_1_iv`, `lemma_1_iv_differences` | `BridgeDesign.lean`, `BridgeConcentration.lean` | (i)–(ii): the orders of the remainders are cited (rates of the floor; del Barrio and Loubes, 2019). (iii): on a finite space the limit of `n Var Δ̃` is cited (Sommerfeld and Munk, 2018, the delta method and uniform integrability); the step to Proposition 10 (ii) is proved. (iv): points in a set of diameter `R` and the Efron–Stein inequality (cited); the bounded differences of `Δ̃` and `Var Δ̃ ≤ 3R⁴/(2n)` are proved |
| Proposition 10 | `proposition_10_variance`, `proposition_10_limit`, `proposition_10_size`, `proposition_10_sd`, `proposition_10_extrapolation`, `proposition_10_extrapolation_fixed`, `proposition_10_size_limit`, `proposition_10_size_ratio`, `proposition_10_size_ratio_fixed` | `BridgeDesign.lean` | (i): the variance of the linear part for every `n`, and Slutsky's step; the central limit theorem for the linear part of Assumption A2 is cited. (ii): remainders `o(n^{-1/2})` in `L²` and `σ_AB > 0`; the limits of `n^{1/2} sd(Δ̃)`, of the extrapolated MDD and of `n*(Δ)` (the smallest size with `MDD ≤ Δ`, positive MDD at every size) are proved, jointly in `n₀` and `n` or `Δ`, and for a fixed pilot |
| Theorem 2 | `section_5_3_repeated_rows`, `theorem_2_i`, `theorem_2_i_identity`, `theorem_2_ii_lower`, `theorem_2_ii`, `theorem_2_ii_limit`, `theorem_2_iii_variance`, `theorem_2_iii_sd`, `theorem_2_iii_saving`, `theorem_2_iii_rows` | `BridgeUnequal.lean` | (i): none. (ii): any `m` of the `m + 1` rows have the law of a sample; for the limit, the triangle inequality of `W₂` (cited) and `E W₂²(ν_m, Q) → 0`. (iii): the remainder of the theorem of del Barrio and Loubes and the central limit theorem (cited); the limit in law is `proposition_10_limit` |
| Proposition 11 | `proposition_11`, `proposition_11_exponent`, `proposition_11_elasticity`, `proposition_11_log_identities` | `BridgeDesign.lean`, `CertgenFormal/Sizing.lean` | `0 < f < C`; derivatives of real functions, and exact identities in log coordinates |
| Appendix C.2, admissibility and the interval | `Gate.*`, `Interval.*`, `Severity.*` (core) | `CertgenFormal/Gate.lean`, `Interval.lean`, `Severity.lean` | the rule is fail-closed: a missing p-value or a profile that does not decrease is never admissible, and an inadmissible profile gets no prescription |
| Definition 3, the debiased skill | `definition_3_reference`, `definition_3_exact`, `definition_3_zero_floor`, `definition_3_family`, `definition_3_skill_family`, `definition_3_skill_limit`, `section_6_1_one_sided`, `section_6_1_beyond` | `BridgeSkill.lean` | on the family the debiased score is exactly `W₂²` at every size; off the family, the bracket of Proposition 5 and vanishing floors |
| Proposition 12 | `proposition_12_baseline`, `proposition_12_second_moment`, `proposition_12_half`, `constant_generator` | `CertgenFormal/Vacuity.lean`, `BridgeBracket.lean`, `CertgenFormal/Probability.lean` | `E S ≥ φ(N)/2` uses the triangle inequality of the discrepancy |
| Lemma 2 | `lemma_2`, `lemma_2_coupling`, `lemma_2_finite` | `BridgeEmpirical.lean`, `CertgenFormal/Population.lean` | none |
| Proposition 13 | `proposition_13`, `proposition_13_direct`, `proposition_13_general_cost` | `BridgeEmpirical.lean`, `CertgenFormal/Pullback.lean` | none: every bijection of the latent points gives the bound, and optimality only makes it tight |

The distance-scale ratio `(D − f)/(D_B − f)`, which §6.1 compares with the
debiased skill, is treated in `CertgenFormal/Skill.lean` (scale invariance
and monotonicity) and `CertgenFormal/Analysis.lean` (its limit as the floor
vanishes).

## Cited, not proved

Where a statement uses one of the following theorems of the literature, the
Lean theorem takes it as a hypothesis, named in its statement:

* the triangle inequality of `W₂` between general laws (the gluing lemma).
  Between empirical laws of equal size it follows from
  `notation_D2_eq_w2sq`;
* the rates of the floor (Fournier and Guillin; Weed and Bach) and the
  orders of the remainders in Lemma 1;
* the central limit theorems: the expansion of del Barrio and Loubes
  (2019) behind Assumption A2 and its case `P = Q` in §4.2, the central
  limit theorem for its linear part in Proposition 10, and the asymptotic
  normality that Proposition 9 (i)–(ii) assumes;
* on a finite space, the limit in law of Sommerfeld and Munk (2018,
  Theorem 4) with the delta method, and the convergence of `n Var Δ̃`
  (Lemma 1 (iii));
* McDiarmid's inequality (Proposition 9 (iii)) and the Efron–Stein
  inequality with bounded differences (Lemma 1 (iv)), stated as properties
  of the sample (`Concentration.McDiarmidLower`, `Concentration.EfronSteinBD`,
  `Variance.EfronStein`)
  that the cited theorems provide for independent coordinates.

The steps from these to the stated limits and bounds are proved.

## Probability in the bridge

A law on a space `S` is an expectation functional `Expectation ℝ S`: a
functional with four laws, namely monotonicity, additivity, constants and
scalar homogeneity. A coupling of `P` and `Q` is such a law on `S × S` with
marginals `P` and `Q`, and `Bracket.w2sq P Q` is the infimum of
`E ‖u − w‖²` over couplings.

* Finite probability spaces are models.
* So is integration against a probability measure, wherever the integrals
  that a proof uses exist. The interface does not itself carry
  integrability or countable additivity, and no proof uses them.
* The interface asks for the expectation of every function, which a measure
  on an infinite space gives for the integrable ones only. For such a measure
  a theorem is read for the functions that its proof names. The hypotheses are
  written so that finite spaces satisfy them literally: in the asymptotic
  statements the space `Ω n` changes with `n`, and `Contracts` in Theorem 1
  (iii) concerns the displacement of the empirical potentials only.
* Independence is written as an iterated expectation, or, for the
  inequalities of McDiarmid and of Efron and Stein, as the property of the
  sample that they provide.

Proposition 1 is the exception: it needs the absence of atoms, so it is
proved for Mathlib's measures, with `Measure.pi`, `Measure.prod` and the
Lebesgue and Bochner integrals.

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

The bridge discharges every interface over `Real`:

| interface | model in the bridge |
| --- | --- |
| the arithmetic base | `Real` |
| `Discrepancy` | every metric space |
| `HasSqrt` | `Real.sqrt` |
| `Expectation` | finite weighted sums |
| `Analysis` | `Real.rpow` |
| `SymCdf` | the logistic law (the instance), the uniform law on [−1, 1] with a clamped quantile, and the standard Gaussian law of Mathlib (`gaussianReal 0 1`) |

The Gaussian quantile is the left-continuous inverse of the distribution
function. The quantile is required to be monotone on the open unit interval
only, since laws with full support, the Gaussian among them, have no finite
quantile at 0 or 1.

## Axiom audit

Every pinned result runs `#print axioms`, and its output is checked with
`#guard_msgs`. A proof that used `sorry` or acquired a new axiom therefore
fails the build.

* **Core:** `Boundary.lean` pins 61 results.
* **Bridge:** `BridgePaper.lean` pins the 106 named statements of the paper,
  and `BridgeKantorovich.lean`, `BridgeAffine.lean` and
  `BridgeGaussian.lean` pin their own results.

| axioms | named statements of the paper |
| --- | --- |
| none | 5 |
| `propext`, `Quot.sound` | 1 |
| `propext`, `Classical.choice`, `Quot.sound` | 100 |

No axiom outside the three standard ones of classical reasoning in Lean
(`propext`, `Classical.choice`, `Quot.sound`) appears.

## Building

```bash
elan toolchain install leanprover/lean4:v4.15.0
lake build                      # the core: under a minute, no network
cd bridge && lake build         # the bridge: Mathlib v4.15.0 and its dependencies
```

`bridge/lake-manifest.json` pins Mathlib and every dependency to a commit.
Running `lake exe cache get` in `bridge/` downloads the compiled Mathlib
instead of building the modules the bridge imports from source.

`python tools/build_lean.py [--bridge-dir DIR]` builds the core in a
temporary copy, and the bridge in DIR, a working copy of `formal/` prepared
once as above. It records the outcome in `results/lean_build.json` and
`results/lean_bridge_build.json`:

* the number of Lean warnings;
* for the bridge, the modules built, the number of named statements and the
  axioms they use;
* a digest of the sources without comments.

`tests/test_formal.py` checks that the records certify the current code,
that every named statement is pinned, and that no statement uses an axiom
beyond the three standard ones.

## Layout

```text
CertgenFormal/
  Order.lean, DivField.lean       the arithmetic base
  Discrepancy.lean                metric base, Proposition 1 for finitely many values
  Probability.lean                expectations, the factor-two bridge, the best constant generator
  Moments.lean                    the vanishing covariance (Proposition 4)
  MonteCarlo.lean                 the counting lemma of Monte Carlo p-values
  Exchangeable.lean               exactness of an invariant randomisation test (Proposition 7)
  Quantile.lean, Severity.lean    power algebra and severity (§5.1, Appendix C.2)
  Sizing.lean, Gate.lean          the prescription and the admissibility rule (Appendix C.2, Proposition 11)
  Interval.lean                   the prescription interval
  Vacuity.lean                    the constant baseline (Proposition 12)
  Pullback.lean, Population.lean  Lemma 2, Proposition 13 for a general cost
  Kantorovich.lean                plans, matchings, the integral-optimum reduction
  Skill.lean, Analysis.lean       the distance-scale ratio and its limit
  Boundary.lean                   the formalisation boundary and the axiom audit
bridge/
  Bridge.lean                     every interface over Real; logistic and uniform laws
  BridgeGaussian.lean             the standard Gaussian law as a model of SymCdf
  BridgeKantorovich.lean          the integral optimum over Real (Birkhoff)
  BridgeAffine.lean               the scalar-affine identity in R^d
  BridgeAssignment.lean           Propositions 2 and 3 in inner product spaces
  BridgeExpectation.lean          linearity, Cauchy–Schwarz, Minkowski, Cantelli
  BridgeBracket.lean              laws, couplings, W₂; Propositions 5, 6, 9 (i)–(ii) and 12
  BridgeFamily.lean               Corollaries 1 and 2, Proposition 4
  BridgeDesign.lean               Propositions 8, 10 and 11, Lemma 1 (i)–(iii), §4.2
  BridgeFloor.lean                Proposition 1 (Mathlib measures)
  BridgePermutation.lean          Proposition 7 (the Hemerik–Goeman step)
  BridgeSkill.lean                the debiased score and skill (Definition 3)
  BridgeEmpirical.lean            D² = W₂²(μ_n, ν_n), Lemma 2, Proposition 13
  BridgeConcentration.lean        bounded laws: Proposition 9 (iii), Lemma 1 (iv)
  BridgeUnequal.lean              samples of unequal sizes: Theorem 2
  BridgeVariance.lean             the variance at every sample size: Theorem 1 (i), (ii)
  BridgeNullGeometry.lean         the geometry of the empirical potential, for Theorem 1 (iii)
  BridgeNullRate.lean             the order of the null variance: Theorem 1 (iii)
  BridgePaper.lean                one name per statement of the paper; the axiom audit
```
