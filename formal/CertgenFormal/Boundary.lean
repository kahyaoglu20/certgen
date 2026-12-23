import CertgenFormal.Sizing
import CertgenFormal.Vacuity
import CertgenFormal.Pullback
import CertgenFormal.Probability
import CertgenFormal.MonteCarlo
import CertgenFormal.Quantile
import CertgenFormal.Severity
import CertgenFormal.Skill
import CertgenFormal.Interval
import CertgenFormal.Gate
import CertgenFormal.Analysis
import CertgenFormal.Population
import CertgenFormal.Exchangeable
import CertgenFormal.Moments
import CertgenFormal.Kantorovich

/-
# The formalisation boundary

This file is the point of the development. It states, and where possible
machine-checks, **what has been formally verified and what has not**, for
release 5.2.0 of the paper *How Many Samples Does a Generative Evaluation
Need?*.

A formalisation that does not say where it stops invites the reader to
assume it stops nowhere. For a project whose central argument is that an
extrapolation must be licensed by a tested specification, shipping a Lean
development without an explicit boundary would be the same error one level
up.

The development has two parts. The **core** (this directory) is
Mathlib-free: everything in it follows from the short trusted base listed
below. The **bridge** (`bridge/`, Lean 4.15.0 and Mathlib v4.15.0)
discharges the trusted base over the real numbers and proves the
statements of the paper that need real analysis, inner product spaces,
measure theory or Birkhoff's theorem. `bridge/BridgePaper.lean` names every
formal statement of the paper after its number (`proposition_3`,
`corollary_1_distance`, `lemma_2`, ...) and pins the axioms of each name;
`formal/README.md` and Appendix E of the paper give the same map with the
hypotheses of each proof.

## What is proved

In the core, everything listed in the axiom audit below (sixty-one pinned
results):

* the metric base of Proposition 1, and its second part for finitely many
  replicate values: values that sum to zero and include a positive one
  include a negative one;
* Proposition 11 as exact identities in log coordinates, and the
  fail-closed sizing interface: an inadmissible profile yields no
  prescription;
* the first part of Proposition 12 (a certificate whose statistical term
  exceeds the trivial scale says less than the constant generator), the
  factor-½ bridge between the two-sample and the one-sample distance, and
  why a criterion stated on the two-sample surrogate would not follow;
* Proposition 13 for a general ground cost: any bijection of the latent
  points bounds the empirical transport cost of the decoded points, the
  Lipschitz route is never better, and optimality is needed only for
  tightness;
* from a four-law expectation interface (monotonicity, additivity,
  constants, scalar homogeneity): the integrated triangle inequality, the
  factor-½ bridge in expectation, the Fréchet mean as the best constant
  generator (the reference T0), and that no statistic separates two
  generators with the same sample law;
* the validity of both Monte-Carlo p-value tails, the equivalence of the
  pooled form with the code's `(count + 1)/(B + 1)`, the significance floor
  `1/(B + 1)` and the `B ≥ 19` budget line; exactness of a randomisation
  test whenever the vector of statistics is invariant under the group that
  generates it (the step behind Proposition 7);
* the antisymmetry argument behind Proposition 4: the covariance of the
  symmetric and the antisymmetric part of the translated distance vanishes;
* the power algebra of the minimum detectable difference (§5.1), the
  fifty-percent power of the two-standard-deviation rule, the severity
  bounds and the well-posedness of the severity alternative (Appendix C.2);
* interval endpoint propagation, width growth with the log-gap and the
  exactness of the extrapolation label (Appendix C.2);
* the admissibility rule's fail-closed discipline (Appendix C.2): a missing
  p-value is not a pass, a profile that does not decrease is not
  admissible, and an inadmissible profile makes the sizing interface
  return nothing;
* the scale invariance, monotonicity and limit of the distance-scale ratio
  `(D − f)/(D_B − f)` that §6.1 holds against the debiased skill;
* Lemma 2 at the level of expectation functionals, and the reduction of the
  Kantorovich value to the assignment value under the integral-optimum
  property.

In the bridge, pinned in `bridge/BridgePaper.lean`: Proposition 1 for
atomless laws (Mathlib product measures and Bochner integral); the identity
`D²(X, Y) = W₂²(μ_n, ν_n)` over all couplings of the empirical laws;
Propositions 2 and 3 in every real inner product space, including the
characterisation of the scalar-affine maps and the counterexample in
dimension one; Corollaries 1 and 2 (including `W₂²(P, T#P)`, without
Brenier's theorem), with the one-sided and hedged corrections; Propositions
4 to 13 and Lemmas 1 and 2 under the hypotheses stated in each theorem,
including the bounded differences of the plug-in distance and the bounds
for every `n` on a bounded set (Proposition 9 (iii), Lemma 1 (iv)) and the
limits of the variance-based rule (Proposition 10 (ii)); the properties of
the debiased skill of Definition 3; and the Gaussian law as a model of the
quantile interface.

Each `#print axioms` is checked at compile time by `#guard_msgs`. If any
proof were to acquire a `sorry`, `sorryAx` would appear in its axiom list
and **the build would fail**. Completeness is therefore enforced at compile
time, not claimed in prose.

## What is assumed, and where

The trusted base of the core is a short list of class declarations:

1. `Certgen.LinOrdField` (`Order.lean`) -- seventeen laws of a nontrivial
   linearly ordered field: sixteen field and order laws, plus
   nontriviality.
2. `Certgen.Discrepancy` (`Discrepancy.lean`) -- four axioms: the metric
   laws. `W₂` on measures with finite second moment is the intended model.
3. `Certgen.LinOrdFieldDiv` (`DivField.lean`) -- two axioms beyond
   `LinOrdField`: inversion and its cancellation. Used by the statistical
   layer (ratios), not by the core propositions, which remain
   division-free.
4. The statistical interfaces: `Expectation` (four laws), `SymCdf` (eight
   laws, with a quantile monotone on the open unit interval), `HasSqrt`
   (three laws). Each is stated at the strength the corresponding theorem
   needs and no more.
5. The analysis layer: `Analysis` (three laws beyond `LinOrdFieldDiv`:
   positivity of powers, monotonicity in the base, unboundedness of
   `n ↦ (n : α)^s` for positive exponents).

The whole of items 1-5 is discharged by `Real` in the bridge, with the
logistic, the uniform and the standard Gaussian law as models of `SymCdf`
(`BridgeGaussian.lean` builds the Gaussian quantile as the left-continuous
inverse of Mathlib's distribution function).

The probabilistic statements of the bridge are proved for laws given as
expectation functionals with the four laws, and a coupling is such a law on
pairs with the given marginals. Finite probability spaces are models, and so
is the Lebesgue integral wherever the integrals that a proof uses exist; the
interface does not itself carry integrability or countable additivity,
which no proof here needs. Proposition 1 is the exception, proved for
Mathlib's measures because it needs the absence of atoms.

## Cited, not formalised

These are theorems of the literature on which the paper relies. Where a
statement of the paper uses one, the Lean theorem takes it as a hypothesis,
named in its statement:

* the triangle inequality of `W₂` between general laws (the gluing lemma),
  used by the lower bound of Proposition 5 and by `E S ≥ φ(N)/2` in
  Proposition 12; between empirical laws of equal size it follows from the
  identity `D² = W₂²` and the triangle inequality of `ℓ²`;
* the rates of the floor (Fournier and Guillin, Weed and Bach) and the
  orders of the remainders in Lemma 1;
* the central limit theorems: the expansion of del Barrio and Loubes
  behind Assumption A2 and its case `P = Q` (the order of the minimum
  detectable shift, §4.2), the central limit theorem for its linear part in
  Proposition 10, and the asymptotic normality that Proposition 9 (i)-(ii)
  assumes;
* on a finite space, the limit in law of Sommerfeld and Munk (Theorem 4)
  with the delta method, and the convergence of `n Var Δ̃` (Lemma 1 (iii));
* the inequalities of McDiarmid (Proposition 9 (iii)) and of Efron and
  Stein with bounded differences (Lemma 1 (iv)), as properties of a sample
  with independent coordinates.
  The steps from these to the stated limits and bounds (Slutsky's step, the
  asymptotic level and coverage, the limits of the sample-size rule, the
  level, coverage and variance for every `n`) are proved.

## What is NOT formalised, and cannot be

The following are **measurements, not theorems**, and no proof assistant
can establish them. They are reported in the paper with their artifacts and
their Monte-Carlo error, which is the appropriate standard of evidence for
an empirical claim:

* that the floor of a real benchmark table obeys a single power law over a
  given grid (what the specification test *tests*; where it rejects, the
  sizing interface returns nothing, which is itself a proved property);
* the value of any fitted exponent, constant, or interval width;
* the calibrated level of the prescription interval (Appendix C.2, Appendix C.7);
* the size and power of the specification tests and the severity
  thresholds `δ₅₀` (Appendix C.2, Appendix C.6);
* the level and power of the permutation, copying and equivalence tests as
  measured (§4, Appendices B.3 to B.6), and the bias and spread of the
  centred and hedged estimators where the truth is known;
* the calibration of the specification tests on heavy-tailed, discrete and
  mixed laws, and the sensitivity of the fitted floor laws to their
  weights;
* the resolution atlas (§7.3), the out-of-sample checks of the two rules
  (Appendix C.4) and the results on trained generators (§8);
* the statistical term against its bracket, the direct ratios and the
  reference tables (Appendix D.2, Appendix D.5 and D.6);
* the measured tightness and cost of the plan-pullback bound against the
  exact distance and the spectral-norm certificate (Appendix D.3, Appendix D.7).

## The analysis, population and Kantorovich layers

Of the results that need more than the trusted base (limits, powers, or
measure theory), the core proves two in full:

* the limit of the distance-scale ratio (V → D(P,Q)/D(P,Q_B) for fixed
  Q ≠ P, V → 0 for Q = P) -- `Analysis.lean` extends the trusted base by
  exactly three power laws, defines the classical ε–N limit for sequences,
  proves the limit algebra (constants, sums, negatives, differences,
  quotients with the denominator bounded away from zero), proves that the
  power-law floor `C·(n+1)^(-s)` vanishes, and derives both halves;
* Lemma 2 -- `Population.lean` proves, from the four-law expectation
  interface alone, that the pushforward of a coupling is a coupling
  (`pushforward_is_coupling`) and therefore that the transport cost is at
  most the expected cost of the pushed-forward plan (`ppc_population`).

The third, the exact-W₂/Kantorovich equivalence (the integral-optimum
theorem behind computing exact W₂ by assignment), is formalised in
`Kantorovich.lean` up to its combinatorial core: the plan and matching
structures and their costs are defined, the cycle-signature machinery is
proved from the ordered-field axioms alone, and the integral-optimum
property is stated as `HasIntegralOptimum`, with the reduction
`assignment_le_plan_of_integral_optimum` proved. Over the real numbers the
property is a theorem: `bridge/BridgeKantorovich.lean` proves
`hasIntegralOptimum_real` from Mathlib's Birkhoff--von Neumann theorem, and
`bridge/BridgeEmpirical.lean` extends it from doubly stochastic matrices to
every coupling of two empirical laws, which gives `D² = W₂²(μ_n, ν_n)`. In
the Mathlib-free core the property remains an assumption of the reduction
(the walk-shift-peel recursion is not formalised) -- stated, not papered
over.

The relationship between the two halves is the honest one: the theorems say
what follows *if* the empirical premises hold, and the paper measures
whether they hold. `Sizing.requiredLogN_eq_none` and `Gate.gate_nan_not_pass`
are the formal statements that when a premise is not established, the
software returns nothing at all.
-/

namespace Certgen
namespace Boundary

/-! ## Axiom audit

Each `#guard_msgs` below pins the exact axiom list of one exported theorem.
`sorryAx` in any list fails the build. -/

-- Core: distinct points are at positive discrepancy (the base of Proposition 1).
/-- info: 'Certgen.Discrepancy.pos_of_ne' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.Discrepancy.pos_of_ne

-- Core: Proposition 1, second part, for finitely many replicate values.
/-- info: 'Certgen.Replicates.exists_neg_of_sum_zero' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.Replicates.exists_neg_of_sum_zero

-- Core: Proposition 11, sizing sensitivity (constant perturbation).
/-- info: 'Certgen.Sizing.log_required_perturb_const' does not depend on any axioms -/
#guard_msgs in
#print axioms Certgen.Sizing.log_required_perturb_const

-- Core: Proposition 11, sizing sensitivity (exponent perturbation).
/-- info: 'Certgen.Sizing.log_required_perturb_exponent' does not depend on any axioms -/
#guard_msgs in
#print axioms Certgen.Sizing.log_required_perturb_exponent

-- Core: Proposition 11, the two sensitivities stated together.
/-- info: 'Certgen.Sizing.sensitivity_asymmetry' does not depend on any axioms -/
#guard_msgs in
#print axioms Certgen.Sizing.sensitivity_asymmetry

-- Core: monotonicity of the sizing rule.
/-- info: 'Certgen.Sizing.log_required_mono' does not depend on any axioms -/
#guard_msgs in
#print axioms Certgen.Sizing.log_required_mono

-- Core: the fail-closed sizing interface (NaN case).
/-- info: 'Certgen.Sizing.requiredLogN_eq_none' depends on axioms: [propext] -/
#guard_msgs in
#print axioms Certgen.Sizing.requiredLogN_eq_none

-- Core: the fail-closed sizing interface (characterisation).
/-- info: 'Certgen.Sizing.requiredLogN_isSome_iff' depends on axioms: [propext] -/
#guard_msgs in
#print axioms Certgen.Sizing.requiredLogN_isSome_iff

-- Core: the interface returns the inversion and nothing else.
/-- info: 'Certgen.Sizing.requiredLogN_eq_raw' depends on axioms: [propext] -/
#guard_msgs in
#print axioms Certgen.Sizing.requiredLogN_eq_raw

-- Core: Proposition 12, first part (the constant baseline).
/-- info: 'Certgen.Certificate.vacuous_of_statistical_exceeds' does not depend on any axioms -/
#guard_msgs in
#print axioms Certgen.Certificate.vacuous_of_statistical_exceeds

-- Core: the contrapositive a practitioner uses.
/-- info: 'Certgen.Certificate.statistical_le_of_nonVacuous' does not depend on any axioms -/
#guard_msgs in
#print axioms Certgen.Certificate.statistical_le_of_nonVacuous

-- Core: the surrogate does not transfer.
/-- info: 'Certgen.surrogate_does_not_transfer' depends on axioms: [propext] -/
#guard_msgs in
#print axioms Certgen.surrogate_does_not_transfer

-- Core: the factor-½ bridge, positive form.
/-- info: 'Certgen.exists_half_bridge' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.exists_half_bridge

-- Core: Proposition 13, the plan-pullback bound for a general cost.
/-- info: 'Certgen.ppc_le_cost' does not depend on any axioms -/
#guard_msgs in
#print axioms Certgen.ppc_le_cost

-- Core: the Lipschitz step is optional.
/-- info: 'Certgen.ppc_le_lipschitz' does not depend on any axioms -/
#guard_msgs in
#print axioms Certgen.ppc_le_lipschitz

-- Core: validity never requires optimality.
/-- info: 'Certgen.ppc_valid_for_any_bijection' does not depend on any axioms -/
#guard_msgs in
#print axioms Certgen.ppc_valid_for_any_bijection

-- Statistical layer: the integrated triangle inequality.
/-- info: 'Certgen.ExpectationOps.E_dist_triangle' does not depend on any axioms -/
#guard_msgs in
#print axioms Certgen.ExpectationOps.E_dist_triangle

-- Statistical layer: the factor-½ bridge, in expectation.
/-- info: 'Certgen.ExpectationOps.E_one_sample_ge_half' does not depend on any axioms -/
#guard_msgs in
#print axioms Certgen.ExpectationOps.E_one_sample_ge_half

-- Statistical layer: no statistic separates generators with the same sample law.
/-- info: 'Certgen.ExpectationOps.no_detector_separates' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.ExpectationOps.no_detector_separates

-- Statistical layer: the Fréchet decomposition (T0 baseline).
/-- info: 'Certgen.ExpectationOps.frechet_decomposition' depends on axioms: [Quot.sound] -/
#guard_msgs in
#print axioms Certgen.ExpectationOps.frechet_decomposition

-- Statistical layer: the Fréchet mean is optimal (T0 optimal among
-- constant generators).
/-- info: 'Certgen.ExpectationOps.frechet_optimal' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.ExpectationOps.frechet_optimal

-- Statistical layer: validity of the upper-tail Monte-Carlo p-value.
/-- info: 'Certgen.MC.mc_upper_valid' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.MC.mc_upper_valid

-- Statistical layer: validity of the lower-tail Monte-Carlo p-value.
/-- info: 'Certgen.MC.mc_lower_valid' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.MC.mc_lower_valid

-- Statistical layer: exactness of the permutation test from exchangeability
-- (Exchangeable.lean): the counting bound above becomes a statement about a
-- test once the law of the vector of statistics is invariant.
/-- info: 'Certgen.Exch.randomization_valid_of' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.Exch.randomization_valid_of

/-- info: 'Certgen.Exch.exchangeable_upper_valid' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.Exch.exchangeable_upper_valid

/-- info: 'Certgen.Exch.exchangeable_lower_valid' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.Exch.exchangeable_lower_valid

/-- info: 'Certgen.Exch.permutation_pvalue_valid' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.Exch.permutation_pvalue_valid

/-- info: 'Certgen.Exch.permutation_pvalue_lower_valid' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.Exch.permutation_pvalue_lower_valid

-- Statistical layer: moments of a translated generator (Moments.lean); the
-- covariance of the symmetric and the antisymmetric part vanishes.
/-- info: 'Certgen.Moments.antisym_mean_zero' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.Moments.antisym_mean_zero

/-- info: 'Certgen.Moments.sym_antisym_product' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.Moments.sym_antisym_product

/-- info: 'Certgen.Moments.translation_moments' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.Moments.translation_moments

-- Statistical layer: the pooled form is exactly the code's p-value.
/-- info: 'Certgen.MC.pUp_pool_code' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.MC.pUp_pool_code

-- Statistical layer: the significance floor 1/(n_rep+1).
/-- info: 'Certgen.MC.pUpCode_min' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.MC.pUpCode_min

-- Statistical layer: the n_rep >= 19 budget line.
/-- info: 'Certgen.MC.n_rep_floor_19' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.MC.n_rep_floor_19

-- Statistical layer: the MDD power algebra.
/-- info: 'Certgen.Power.mdd_power' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.Power.mdd_power

-- Statistical layer: the two-standard-deviation rule has fifty percent power.
/-- info: 'Certgen.Power.power_at_critical_value' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.Power.power_at_critical_value

-- Statistical layer: the severity lower bound.
/-- info: 'Certgen.Power.severity_lower' depends on axioms: [propext] -/
#guard_msgs in
#print axioms Certgen.Power.severity_lower

-- Statistical layer: the severity upper bound.
/-- info: 'Certgen.Power.severity_upper' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.Power.severity_upper

-- Statistical layer: square roots of positives are positive.
/-- info: 'Certgen.Severity.sqrt_pos' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.Severity.sqrt_pos

-- Statistical layer: no slope of the severity alternative can flip.
/-- info: 'Certgen.Severity.slopes_negative' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.Severity.slopes_negative

-- Statistical layer: the half-slope ratio is exactly the drift.
/-- info: 'Certgen.Severity.ratio_is_drift' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.Severity.ratio_is_drift

-- Statistical layer: midpoint anchoring of the alternative.
/-- info: 'Certgen.Severity.anchored' does not depend on any axioms -/
#guard_msgs in
#print axioms Certgen.Severity.anchored

-- Statistical layer: scale invariance of the distance-scale ratio (§6.1).
/-- info: 'Certgen.Skill.vacuity_scale' does not depend on any axioms -/
#guard_msgs in
#print axioms Certgen.Skill.vacuity_scale

-- Statistical layer: monotonicity of the distance-scale ratio.
/-- info: 'Certgen.Skill.vacuity_mono' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.Skill.vacuity_mono

-- Statistical layer: interval endpoint propagation.
/-- info: 'Certgen.Interval.logn_bounds' does not depend on any axioms -/
#guard_msgs in
#print axioms Certgen.Interval.logn_bounds

-- Statistical layer: width grows linearly in the log-gap.
/-- info: 'Certgen.Interval.width_grows' does not depend on any axioms -/
#guard_msgs in
#print axioms Certgen.Interval.width_grows

-- Statistical layer: the extrapolation label is exact.
/-- info: 'Certgen.Interval.extrapolation_label' does not depend on any axioms -/
#guard_msgs in
#print axioms Certgen.Interval.extrapolation_label

-- Statistical layer: a NaN is not a pass.
/-- info: 'Certgen.Gate.gate_nan_not_pass' does not depend on any axioms -/
#guard_msgs in
#print axioms Certgen.Gate.gate_nan_not_pass

-- Statistical layer: the pass condition, unfolded.
/-- info: 'Certgen.Gate.gate_pass_char' does not depend on any axioms -/
#guard_msgs in
#print axioms Certgen.Gate.gate_pass_char

-- Statistical layer: a profile that does not decrease is not admissible.
/-- info: 'Certgen.Gate.gate_not_decreasing_not_pass' does not depend on any axioms -/
#guard_msgs in
#print axioms Certgen.Gate.gate_not_decreasing_not_pass

-- Statistical layer: a p-value below the threshold is not a pass.
/-- info: 'Certgen.Gate.gate_reject_not_pass' does not depend on any axioms -/
#guard_msgs in
#print axioms Certgen.Gate.gate_reject_not_pass

-- Statistical layer: the admissibility rule composes with the sizing
-- interface, fail-closed.
/-- info: 'Certgen.Gate.gate_fail_closed_through_sizing' depends on axioms: [propext] -/
#guard_msgs in
#print axioms Certgen.Gate.gate_fail_closed_through_sizing

-- Analysis layer: the power-law floor vanishes.
/-- info: 'Certgen.Analysis.powLaw_tendsto_zero' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.Analysis.powLaw_tendsto_zero

-- Analysis layer: the limit of the distance-scale ratio.
/-- info: 'Certgen.Analysis.vacuity_tendsto' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.Analysis.vacuity_tendsto

-- Analysis layer: the equal-law case, V → 0.
/-- info: 'Certgen.Analysis.vacuity_tendsto_self' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.Analysis.vacuity_tendsto_self

-- Analysis layer: the composed asymptotic under the paper's floor model.
/-- info: 'Certgen.Analysis.skill_asymptotic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.Analysis.skill_asymptotic

-- Analysis layer: the composed equal-law asymptotic.
/-- info: 'Certgen.Analysis.skill_asymptotic_self' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Certgen.Analysis.skill_asymptotic_self

-- Population layer: Lemma 2, the pushforward of a coupling is a coupling.
/-- info: 'Certgen.Population.pushforward_is_coupling' does not depend on any axioms -/
#guard_msgs in
#print axioms Certgen.Population.pushforward_is_coupling

-- Population layer: the plan-pullback bound, population form.
/-- info: 'Certgen.Population.ppc_population' does not depend on any axioms -/
#guard_msgs in
#print axioms Certgen.Population.ppc_population

-- Population layer: validity does not require coupling optimality.
/-- info: 'Certgen.Population.ppc_population_any_coupling' does not depend on any axioms -/
#guard_msgs in
#print axioms Certgen.Population.ppc_population_any_coupling

-- Kantorovich layer: the reduction of the value equivalence to the
-- integral-optimum property. The property itself is proved over Real in
-- bridge/BridgeKantorovich.lean (hasIntegralOptimum_real).
/-- info: 'Certgen.Kantorovich.assignment_le_plan_of_integral_optimum' does not depend on any axioms -/
#guard_msgs in
#print axioms Certgen.Kantorovich.assignment_le_plan_of_integral_optimum

/-! ## A worked model

To show the interfaces are not vacuous: `Unit` is not a model of
`LinOrdField` (`zero_ne_one` fails), and the identity assignment witnesses
attainment for `IsEmpiricalW` whenever the identity's cost is minimal, so
the empirical transport predicate is satisfiable. The compiled Mathlib
bridge (`bridge/Bridge.lean`, `bridge/BridgeKantorovich.lean`) discharges the
full trusted base against `Real` and metric spaces. -/

/-- The identity assignment always witnesses attainment when the cost of the
identity is the claimed optimum, so `IsEmpiricalW` is not vacuous. -/
example {α : Type} [LinOrdField α] {ι X : Type} (c : X → X → α)
    (z z' : ι → X) (idx : List ι)
    (hmin : ∀ sigma : Assignment ι,
      cost c z z' Assignment.id' idx ≤ cost c z z' sigma idx) :
    IsEmpiricalW c z z' idx (cost c z z' Assignment.id' idx) :=
  { le_cost := hmin, attained := ⟨Assignment.id', rfl⟩ }

end Boundary
end Certgen
