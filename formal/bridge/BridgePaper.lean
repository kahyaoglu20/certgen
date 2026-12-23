import Bridge
import BridgeKantorovich
import BridgeAffine
import BridgeGaussian
import BridgeAssignment
import BridgeExpectation
import BridgeBracket
import BridgeFamily
import BridgeDesign
import BridgeFloor
import BridgePermutation
import BridgeSkill
import BridgeEmpirical
import BridgeConcentration
import BridgeUnequal
import BridgeVariance
import BridgeNullGeometry
import BridgeNullRate

/-!
# The statements of the paper and their Lean theorems

One name per formal statement of *How Many Samples Does a Generative
Evaluation Need?* (release 5.2.0), in the order of the paper, each an alias
of the theorem that proves it; the statements and their hypotheses are those
of the aliased theorems. Appendix E of the paper and `formal/README.md` give
the same map with what each proof assumes. The axioms of every name below
are pinned at the end of the file: a proof that acquired `sorry` or a new
axiom would fail the build.

The probabilistic statements are proved for the expectation interface of the
core (four laws; finite probability spaces are models, and the Lebesgue
integral wherever the integrals that a proof uses exist), except
Proposition 1, which is proved for Mathlib's product measures and Bochner
integral. Cited theorems enter as hypotheses, named in the statements: the
central limit theorem and the theorem of del Barrio and Loubes as limits of
probabilities, the limit of Sommerfeld and Munk as a limit of variances, and
the inequalities of McDiarmid and of Efron and Stein as properties of a
sample (`Concentration.McDiarmidLower`, `Concentration.EfronSteinBD`,
`Variance.EfronStein`), which
the cited theorems provide for independent coordinates. A coupling is a law on `S × S` with the given marginals and
`W₂²` is the infimum of the transport cost over couplings; the identity
`notation_D2_eq_w2sq` shows that the plug-in distance, defined by the
assignment problem, is this `W₂²` between the two empirical laws.
-/

namespace CertgenBridge
namespace Paper

/-! ## Section 3: the floor and the scalar-affine family -/

/-- Section 3.1: the plug-in distance is the Wasserstein distance of the two
empirical measures, `D²(X, Y) = W₂²(μ_n, ν_n)`. -/
alias notation_D2_eq_w2sq := Empirical.w2sq_emp_eq_D2

/-- **Proposition 1**, first part: for an atomless law and `n ≥ 1` the floor
`φ_P(n) = E D(X, X')` is positive. -/
alias proposition_1_floor := Floor.floor_pos
/-- **Proposition 1**, first part, for the squared floor `φ₂,P(n)`. -/
alias proposition_1_sq_floor := Floor.sq_floor_pos
/-- **Proposition 1**: `W₂(P, P) = 0`. -/
alias proposition_1_self := Bracket.w2sq_self
/-- **Proposition 1**, second part: an integrable statistic with expectation
zero that is not almost surely constant is negative with positive
probability. -/
alias proposition_1_unbiased := Floor.unbiased_neg
/-- **Proposition 1**, second part, for finitely many replicate values (core). -/
alias proposition_1_unbiased_finite := Certgen.Replicates.exists_neg_of_sum_zero

/-- **Proposition 2**: the identity for every assignment. -/
alias proposition_2_identity := Assignment.cost_aff
/-- **Proposition 2**: the optimal assignments coincide (`λ > 0`). -/
alias proposition_2_assignments := Assignment.isOptimal_aff_iff
/-- **Proposition 2**: the minimum transforms by the same affine map. -/
alias proposition_2_minimum := Assignment.mincost_aff

/-- **Proposition 3** in `ℝ^p`, `p ≥ 2`. -/
alias proposition_3 := Assignment.preservesOptimal_iff_euclidean
/-- **Proposition 3** in every real inner product space of dimension at least two. -/
alias proposition_3_general := Assignment.preservesOptimal_iff
/-- **Proposition 3**: samples of size two decide. -/
alias proposition_3_size_two := Assignment.preservesOptimalAt_two_iff
/-- **Proposition 3**, dimension one: every non-decreasing map preserves every
optimal assignment. -/
alias proposition_3_dim_one := Assignment.preservesOptimal_of_monotone
/-- **Proposition 3**, dimension one: `y ↦ y³` is not scalar-affine. -/
alias proposition_3_dim_one_cube := Assignment.cube_not_scalarAffine
/-- **Proposition 3**, dimension one: the costs after `y ↦ y³` are not an affine
image of the costs before it. -/
alias proposition_3_dim_one_cost := Assignment.cube_cost_not_affine

/-- **Corollary 1**: `W₂²(P, T#P) = ‖v‖² + (1 - λ)² τ²`. -/
alias corollary_1_distance := Family.w2sq_family
/-- **Corollary 1**: `E D²(X, T Y) = W₂² + λ φ₂,P(n)`. -/
alias corollary_1_plugin := Family.E_D2_family
/-- **Corollary 1**: `φ₂,Q(n) = λ² φ₂,P(n)`. -/
alias corollary_1_floor := Family.E_D2_family_floor
/-- **Corollary 1**: the geometric correction is exact. -/
alias corollary_1_geometric := Family.geometric_correction
/-- **Corollary 1**: the bias of the arithmetic correction. -/
alias corollary_1_arithmetic := Family.arithmetic_correction
/-- **Corollary 1**: the biases of the one-sided corrections, `(λ - 1) φ₂,P`
and `λ (1 - λ) φ₂,P`. -/
alias corollary_1_one_sided := Family.one_sided_corrections
/-- **Corollary 1**: the hedged correction, the larger of the two, has bias
`|1 - λ| min(1, λ) φ₂,P ≥ 0`. -/
alias corollary_1_hedged := Family.hedged_correction

/-- **Corollary 2**: the minimiser over the dilations and its value. -/
alias corollary_2 := Family.underdispersion_min
/-- **Corollary 2**: the minimiser is below one and beats the exact generator. -/
alias corollary_2_reversal := Family.underdispersion_lt
/-- The minimum expected Wasserstein estimator over the dilations (Section 3.3). -/
alias corollary_2_mew := Family.mew_minimiser

/-- **Proposition 4**: mean and variance of the translated distance. -/
alias proposition_4 := Family.translation_mean_var
/-- **Proposition 4**: the antisymmetry argument (core). -/
alias proposition_4_antisymmetry := Certgen.Moments.sym_antisym_product

/-- **Proposition 5**, upper bound. -/
alias proposition_5_upper := Bracket.w2sq_le_E_D2
/-- **Proposition 5**, the one-sample term. -/
alias proposition_5_one_sample := Bracket.one_sample_bound
/-- **Proposition 5**, lower bound. -/
alias proposition_5_lower := Bracket.bracket_lower

/-- **Proposition 6 (i)**. -/
alias proposition_6_i := Bracket.target_bounds
/-- **Proposition 6 (i)**, the limit. -/
alias proposition_6_i_limit := Bracket.target_tendsto
/-- **Proposition 6 (ii)**. -/
alias proposition_6_ii := Bracket.target_le_of_bias_le
/-- **Proposition 6 (iii)**. -/
alias proposition_6_iii := Bracket.target_family

/-- Section 3.8: between uniform empirical measures of equal size the
transport problem is solved by an assignment. -/
alias section_3_8_assignment := Kantorovich.empirical_w2_attained_by_assignment
/-- Section 3.8: every coupling of two empirical laws of equal size costs at
least the optimal assignment (Birkhoff's theorem). -/
alias section_3_8_couplings := Empirical.D2_le_tcost

/-- **Theorem 1 (i)**: for all `n` and `m`, the variance of `D²` is at most the
expected spread of the empirical potentials between sampled and fresh points
(Efron–Stein inequality cited). -/
alias theorem_1_i := Variance.var_D2u_le_potentials
/-- **Theorem 1 (i)**, the step proved without probability: moving one point
lowers `D²` by at most the difference of its potentials over the size. -/
alias theorem_1_i_moved_point := Variance.D2u_update_ge
/-- **Theorem 1 (ii)**: the upper confidence bound for `W₂(P, Q)` with
Cantelli's factor, for all `n` and `m`. -/
alias theorem_1_ii := Variance.potential_upper_bound_coverage
/-- **Theorem 1 (iii)** at every `n`, with an explicit constant:
`Var D²(X, X') ≤ (1/n) (2 C₀ (φ₂(n) + l²) + 18 R⁴ P(Gᶜ))`. -/
alias theorem_1_iii := NullRate.null_variance_le
/-- **Theorem 1 (iii)**, the bound that holds at every scale: `18 R⁴ / n`. -/
alias theorem_1_iii_bounded := NullRate.null_variance_le_trivial
/-- **Theorem 1 (iii)**, the spread of the potential under `P`: a Poincaré
inequality along segments. -/
alias theorem_1_iii_spread := NullRate.E_E_increment_sq_le
/-- **Theorem 1 (iii)**, the rate `(C / n) (φ₂(n) + (log n / n)^{2/p})`. -/
alias theorem_1_iii_rate := NullRate.null_rate
/-- **Theorem 1 (iii)**, the order of `σ₀`. -/
alias theorem_1_iii_order := NullRate.null_sd_rate

/-! ## Section 4: tests -/

/-- **Proposition 7**: the upper-tail p-value is exact. -/
alias proposition_7 := Permutation.permutation_test_exact
/-- **Proposition 7**: the lower-tail p-value is exact. -/
alias proposition_7_lower := Permutation.permutation_test_exact_lower

/-- **Proposition 8**: the level. -/
alias proposition_8_level := Design.mds_level
/-- **Proposition 8**: the power beyond the minimum detectable shift. -/
alias proposition_8_power := Design.mds_power
/-- Section 4.2: `MDS = o(n^{-1/4})` when `σ₀ = o(n^{-1/2})`. -/
alias section_4_2_mds_order := Design.mds_little_o
/-- **Proposition 9 (i)**: the asymptotic level of the equivalence test, under
the asymptotic normality of the statistic and the consistency of `σ̂`. -/
alias proposition_9 := Bracket.equivalence_asymptotic_level
/-- **Proposition 9 (i)**: the asymptotic coverage of the upper confidence bound. -/
alias proposition_9_coverage := Bracket.upper_bound_asymptotic_coverage
/-- **Proposition 9 (i)**: the finite-sample step behind both. -/
alias proposition_9_finite_step := Bracket.equivalence_level_step
/-- **Proposition 9 (ii)**: the debiased test with estimated floors, when the
correction is exact in expectation and its error is `o_P(σ)`. -/
alias proposition_9_ii := Bracket.debiased_asymptotic_level
/-- **Proposition 9 (ii)** on the scalar-affine family. -/
alias proposition_9_ii_family := Bracket.debiased_asymptotic_level_family
/-- **Proposition 9 (ii)**: an error `o(n^{-1/2})` in `L²` is `o_P(σ)`. -/
alias proposition_9_ii_floor_error := Bracket.floor_error_of_L2
/-- **Proposition 9 (iii)**: for laws on a set of diameter `R`, the level of
the test with margin `R² (log(1/α)/n)^{1/2}` is at most `α` for every `n`. -/
alias proposition_9_iii := Concentration.bounded_equivalence_level_w2
/-- **Proposition 9 (iii)**: the coverage of the upper confidence bound, at
least `1 - α` for every `n`. -/
alias proposition_9_iii_coverage := Concentration.bounded_upper_bound_coverage_w2
/-- **Proposition 9 (iii)**: the bounded differences of `D²`, `R² / n` in each
point. -/
alias proposition_9_iii_differences := Concentration.D2pair_boundedDiff

/-! ## Section 5: comparisons -/

/-- Section 5.1: the power algebra of the minimum detectable difference, for
the Gaussian model of the quantile interface. -/
alias section_5_1_gaussian_power := Gaussian.mdd_power_gaussian

/-- **Lemma 1 (i)**: the joint remainder. -/
alias lemma_1_i := Design.joint_remainder
/-- **Lemma 1 (ii)**: the error of the estimated geometric correction. -/
alias lemma_1_ii := Design.geo_error
/-- **Lemma 1 (ii)**: in mean square. -/
alias lemma_1_ii_mean_square := Design.geo_error_mean_sq
/-- **Lemma 1 (iii)**: on a finite space, the cited limit of `n Var Δ̃` gives
the hypothesis of Proposition 10 (ii). -/
alias lemma_1_iii := Design.sd_tendsto_of_var
/-- **Lemma 1 (iv)**: for laws on a set of diameter `R`,
`Var Δ̃ ≤ 3R⁴ / (2n)` for every `n`. -/
alias lemma_1_iv := Concentration.var_Dtilde_le
/-- **Lemma 1 (iv)**: the bounded differences of `Δ̃`. -/
alias lemma_1_iv_differences := Concentration.Dtilde_boundedDiff

/-- **Proposition 10 (i)**: the variance of the linear part. -/
alias proposition_10_variance := Design.linear_part_variance
/-- **Proposition 10 (i)**: the limit in law, from the central limit theorem for
the linear part (a hypothesis) and the remainder of Assumption A2. -/
alias proposition_10_limit := Design.slutsky
/-- **Proposition 10**: the algebra of eq. (4) at the exact rate. -/
alias proposition_10_size := Design.nstar_spec
/-- **Proposition 10 (ii)**: `n^{1/2} sd(Δ̃) → σ_AB` with remainders
`o(n^{-1/2})` in `L²`. -/
alias proposition_10_sd := Design.rms_tendsto
/-- **Proposition 10 (ii)**: the extrapolated minimum detectable difference,
`n₀` and `n` growing together. -/
alias proposition_10_extrapolation := Design.mdd_ratio_tendsto
/-- **Proposition 10 (ii)**: the extrapolation from a fixed pilot. -/
alias proposition_10_extrapolation_fixed := Design.mdd_ratio_tendsto_fixed
/-- **Proposition 10 (ii)**: `n*(Δ) Δ² → k² σ²_AB` as `Δ → 0⁺`. -/
alias proposition_10_size_limit := Design.nstar_mul_sq_tendsto
/-- **Proposition 10 (ii)**: eq. (4), `n₀ → ∞` and `Δ → 0⁺` together. -/
alias proposition_10_size_ratio := Design.nstar_ratio_tendsto
/-- **Proposition 10 (ii)**: eq. (4) from a fixed pilot. -/
alias proposition_10_size_ratio_fixed := Design.nstar_ratio_tendsto_fixed

/-- Section 5.3: for `m = K n` the distance is an assignment problem on the real
rows repeated `K` times. -/
alias section_5_3_repeated_rows := Unequal.D2u_repeat
/-- **Theorem 2 (i)**: bias, floor and the two unbiased corrections on the
scalar-affine family, for all sizes `n` and `m`. -/
alias theorem_2_i := Unequal.unequal_family
/-- **Theorem 2 (i)**, the identity `W₂²(P, T#Q) = λ W₂²(P, Q) + const` for laws. -/
alias theorem_2_i_identity := Unequal.w2sq_aff
/-- **Theorem 2 (ii)**: `W₂²(P, Q) ≤ E D²_{n,m}`. -/
alias theorem_2_ii_lower := Unequal.w2sq_le_E_D2u
/-- **Theorem 2 (ii)**: `E D²_{n,m+1} ≤ E D²_{n,m}`. -/
alias theorem_2_ii := Unequal.E_D2u_succ_le
/-- **Theorem 2 (ii)**: `E D²_{n,m} → E W₂²(μ_n, Q)`. -/
alias theorem_2_ii_limit := Unequal.E_D2u_tendsto
/-- **Theorem 2 (iii)**: the variance `σ_AB²(K) / n` of the linear part. -/
alias theorem_2_iii_variance := Unequal.linear_part_variance_mul
/-- **Theorem 2 (iii)**: `n^{1/2} sd(Δ̃) → σ_AB(K)`. -/
alias theorem_2_iii_sd := Unequal.sd_tendsto_unequal
/-- **Theorem 2 (iii)**: the saving `S(K)` and its two bounds. -/
alias theorem_2_iii_saving := Unequal.saving_eq
/-- **Theorem 2 (iii)**: the ratio of the real rows needed tends to `S(K)`. -/
alias theorem_2_iii_rows := Unequal.rows_ratio_tendsto

/-- **Proposition 11**: `∂ log n† / ∂ log C = d_eff`. -/
alias proposition_11 := Design.inversion_deriv_logC
/-- **Proposition 11**: `∂ log n† / ∂ d_eff = log (C / f)`. -/
alias proposition_11_exponent := Design.inversion_deriv_exponent
/-- **Proposition 11**: `log (C / f) = log n† / d_eff`. -/
alias proposition_11_elasticity := Design.inversion_log_ratio
/-- **Proposition 11** as exact identities in log coordinates (core). -/
alias proposition_11_log_identities := Certgen.Sizing.sensitivity_asymmetry

/-! ## Section 6: reporting -/

/-- **Definition 3**: the reference generator has skill `0`. -/
alias definition_3_reference := Skill.skill_reference
/-- **Definition 3**: a generator with score `0` has skill `1`. -/
alias definition_3_exact := Skill.skill_exact
/-- **Definition 3**: a generator with zero floor (T0) is scored by its
plug-in distance. -/
alias definition_3_zero_floor := Skill.debiased_zero_floor
/-- **Definition 3**: the debiased score is exact on the scalar-affine family,
at every size. -/
alias definition_3_family := Skill.expected_debiased_eq_w2sq
/-- **Definition 3**: the skill of two members of the family is
`1 - W₂²(P, Q) / W₂²(P, B)` at every size. -/
alias definition_3_skill_family := Skill.skill_family
/-- **Definition 3**: off the family, the skill of the targets tends to
`1 - W₂²(P, Q) / W₂²(P, B)` as the floors vanish. -/
alias definition_3_skill_limit := Skill.skill_tendsto_w2
/-- Section 6.1: the one-sided correction scores a contraction below zero. -/
alias section_6_1_one_sided := Skill.one_sided_neg
/-- Section 6.1: a negative score places a generator beyond the data law. -/
alias section_6_1_beyond := Skill.skill_gt_one

/-! ## Appendix D: certificates -/

/-- **Proposition 12**, first part (core). -/
alias proposition_12_baseline := Certgen.Certificate.vacuous_of_statistical_exceeds
/-- **Proposition 12**: `E S² ≤ φ₂(N)`. -/
alias proposition_12_second_moment := Bracket.statistical_term_bound
/-- **Proposition 12**: `φ(N) ≤ 2 E S` (core). -/
alias proposition_12_half := Certgen.ExpectationOps.E_one_sample_ge_half
/-- The constant generator T0 is the best constant generator (core). -/
alias constant_generator := Certgen.ExpectationOps.frechet_optimal

/-- **Lemma 2**: the image of a coupling is a coupling of the image laws. -/
alias lemma_2_coupling := Empirical.pushforward_coupling
/-- **Lemma 2**: `W₂²(g#Σ, g#Σ') ≤ E_π ‖g(z) - g(z')‖²`. -/
alias lemma_2 := Empirical.pushforward_bound
/-- **Lemma 2** for a finite latent sample and a general ground cost (core). -/
alias lemma_2_finite := Certgen.Population.pushforward_is_coupling
/-- **Proposition 13**: decoded latent samples. -/
alias proposition_13 := Empirical.ppc_decoded
/-- **Proposition 13**: the direct bound from the observations. -/
alias proposition_13_direct := Empirical.ppc_direct
/-- **Proposition 13** for a general ground cost: every bijection bounds the
empirical transport cost (core). -/
alias proposition_13_general_cost := Certgen.ppc_le_cost

end Paper
end CertgenBridge

/-! ## Axiom audit

Every statement above depends on no axiom beyond the three standard ones of
Lean (`propext`, `Classical.choice`, `Quot.sound`); none uses `sorry`. -/

/-- info: 'CertgenBridge.Paper.notation_D2_eq_w2sq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.notation_D2_eq_w2sq

/-- info: 'CertgenBridge.Paper.proposition_1_floor' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_1_floor

/-- info: 'CertgenBridge.Paper.proposition_1_sq_floor' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_1_sq_floor

/-- info: 'CertgenBridge.Paper.proposition_1_self' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_1_self

/-- info: 'CertgenBridge.Paper.proposition_1_unbiased' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_1_unbiased

/-- info: 'CertgenBridge.Paper.proposition_1_unbiased_finite' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_1_unbiased_finite

/-- info: 'CertgenBridge.Paper.proposition_2_identity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_2_identity

/-- info: 'CertgenBridge.Paper.proposition_2_assignments' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_2_assignments

/-- info: 'CertgenBridge.Paper.proposition_2_minimum' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_2_minimum

/-- info: 'CertgenBridge.Paper.proposition_3' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_3

/-- info: 'CertgenBridge.Paper.proposition_3_general' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_3_general

/-- info: 'CertgenBridge.Paper.proposition_3_size_two' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_3_size_two

/-- info: 'CertgenBridge.Paper.proposition_3_dim_one' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_3_dim_one

/-- info: 'CertgenBridge.Paper.proposition_3_dim_one_cube' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_3_dim_one_cube

/-- info: 'CertgenBridge.Paper.proposition_3_dim_one_cost' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_3_dim_one_cost

/-- info: 'CertgenBridge.Paper.corollary_1_distance' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.corollary_1_distance

/-- info: 'CertgenBridge.Paper.corollary_1_plugin' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.corollary_1_plugin

/-- info: 'CertgenBridge.Paper.corollary_1_floor' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.corollary_1_floor

/-- info: 'CertgenBridge.Paper.corollary_1_geometric' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.corollary_1_geometric

/-- info: 'CertgenBridge.Paper.corollary_1_arithmetic' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.corollary_1_arithmetic

/-- info: 'CertgenBridge.Paper.corollary_1_one_sided' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.corollary_1_one_sided

/-- info: 'CertgenBridge.Paper.corollary_1_hedged' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.corollary_1_hedged

/-- info: 'CertgenBridge.Paper.corollary_2' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.corollary_2

/-- info: 'CertgenBridge.Paper.corollary_2_reversal' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.corollary_2_reversal

/-- info: 'CertgenBridge.Paper.corollary_2_mew' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.corollary_2_mew

/-- info: 'CertgenBridge.Paper.proposition_4' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_4

/-- info: 'CertgenBridge.Paper.proposition_4_antisymmetry' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_4_antisymmetry

/-- info: 'CertgenBridge.Paper.proposition_5_upper' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_5_upper

/-- info: 'CertgenBridge.Paper.proposition_5_one_sample' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_5_one_sample

/-- info: 'CertgenBridge.Paper.proposition_5_lower' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_5_lower

/-- info: 'CertgenBridge.Paper.proposition_6_i' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_6_i

/-- info: 'CertgenBridge.Paper.proposition_6_i_limit' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_6_i_limit

/-- info: 'CertgenBridge.Paper.proposition_6_ii' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_6_ii

/-- info: 'CertgenBridge.Paper.proposition_6_iii' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_6_iii

/-- info: 'CertgenBridge.Paper.section_3_8_assignment' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.section_3_8_assignment

/-- info: 'CertgenBridge.Paper.section_3_8_couplings' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.section_3_8_couplings

/-- info: 'CertgenBridge.Paper.theorem_1_i' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.theorem_1_i

/-- info: 'CertgenBridge.Paper.theorem_1_i_moved_point' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.theorem_1_i_moved_point

/-- info: 'CertgenBridge.Paper.theorem_1_ii' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.theorem_1_ii

/-- info: 'CertgenBridge.Paper.theorem_1_iii' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.theorem_1_iii

/-- info: 'CertgenBridge.Paper.theorem_1_iii_bounded' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.theorem_1_iii_bounded

/-- info: 'CertgenBridge.Paper.theorem_1_iii_spread' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.theorem_1_iii_spread

/-- info: 'CertgenBridge.Paper.theorem_1_iii_rate' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.theorem_1_iii_rate

/-- info: 'CertgenBridge.Paper.theorem_1_iii_order' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.theorem_1_iii_order

/-- info: 'CertgenBridge.Paper.proposition_7' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_7

/-- info: 'CertgenBridge.Paper.proposition_7_lower' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_7_lower

/-- info: 'CertgenBridge.Paper.proposition_8_level' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_8_level

/-- info: 'CertgenBridge.Paper.proposition_8_power' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_8_power

/-- info: 'CertgenBridge.Paper.section_4_2_mds_order' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.section_4_2_mds_order

/-- info: 'CertgenBridge.Paper.proposition_9' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_9

/-- info: 'CertgenBridge.Paper.proposition_9_coverage' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_9_coverage

/-- info: 'CertgenBridge.Paper.proposition_9_finite_step' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_9_finite_step

/-- info: 'CertgenBridge.Paper.proposition_9_ii' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_9_ii

/-- info: 'CertgenBridge.Paper.proposition_9_ii_family' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_9_ii_family

/-- info: 'CertgenBridge.Paper.proposition_9_ii_floor_error' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_9_ii_floor_error

/-- info: 'CertgenBridge.Paper.proposition_9_iii' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_9_iii

/-- info: 'CertgenBridge.Paper.proposition_9_iii_coverage' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_9_iii_coverage

/-- info: 'CertgenBridge.Paper.proposition_9_iii_differences' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_9_iii_differences

/-- info: 'CertgenBridge.Paper.section_5_1_gaussian_power' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.section_5_1_gaussian_power

/-- info: 'CertgenBridge.Paper.lemma_1_i' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.lemma_1_i

/-- info: 'CertgenBridge.Paper.lemma_1_ii' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.lemma_1_ii

/-- info: 'CertgenBridge.Paper.lemma_1_ii_mean_square' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.lemma_1_ii_mean_square

/-- info: 'CertgenBridge.Paper.lemma_1_iii' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.lemma_1_iii

/-- info: 'CertgenBridge.Paper.lemma_1_iv' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.lemma_1_iv

/-- info: 'CertgenBridge.Paper.lemma_1_iv_differences' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.lemma_1_iv_differences

/-- info: 'CertgenBridge.Paper.proposition_10_variance' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_10_variance

/-- info: 'CertgenBridge.Paper.proposition_10_limit' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_10_limit

/-- info: 'CertgenBridge.Paper.proposition_10_size' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_10_size

/-- info: 'CertgenBridge.Paper.proposition_10_sd' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_10_sd

/-- info: 'CertgenBridge.Paper.proposition_10_extrapolation' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_10_extrapolation

/-- info: 'CertgenBridge.Paper.proposition_10_extrapolation_fixed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_10_extrapolation_fixed

/-- info: 'CertgenBridge.Paper.proposition_10_size_limit' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_10_size_limit

/-- info: 'CertgenBridge.Paper.proposition_10_size_ratio' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_10_size_ratio

/-- info: 'CertgenBridge.Paper.proposition_10_size_ratio_fixed' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_10_size_ratio_fixed

/-- info: 'CertgenBridge.Paper.section_5_3_repeated_rows' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.section_5_3_repeated_rows

/-- info: 'CertgenBridge.Paper.theorem_2_i' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.theorem_2_i

/-- info: 'CertgenBridge.Paper.theorem_2_i_identity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.theorem_2_i_identity

/-- info: 'CertgenBridge.Paper.theorem_2_ii_lower' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.theorem_2_ii_lower

/-- info: 'CertgenBridge.Paper.theorem_2_ii' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.theorem_2_ii

/-- info: 'CertgenBridge.Paper.theorem_2_ii_limit' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.theorem_2_ii_limit

/-- info: 'CertgenBridge.Paper.theorem_2_iii_variance' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.theorem_2_iii_variance

/-- info: 'CertgenBridge.Paper.theorem_2_iii_sd' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.theorem_2_iii_sd

/-- info: 'CertgenBridge.Paper.theorem_2_iii_saving' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.theorem_2_iii_saving

/-- info: 'CertgenBridge.Paper.theorem_2_iii_rows' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.theorem_2_iii_rows

/-- info: 'CertgenBridge.Paper.proposition_11' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_11

/-- info: 'CertgenBridge.Paper.proposition_11_exponent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_11_exponent

/-- info: 'CertgenBridge.Paper.proposition_11_elasticity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_11_elasticity

/-- info: 'CertgenBridge.Paper.proposition_11_log_identities' does not depend on any axioms -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_11_log_identities

/-- info: 'CertgenBridge.Paper.definition_3_reference' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.definition_3_reference

/-- info: 'CertgenBridge.Paper.definition_3_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.definition_3_exact

/-- info: 'CertgenBridge.Paper.definition_3_zero_floor' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.definition_3_zero_floor

/-- info: 'CertgenBridge.Paper.definition_3_family' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.definition_3_family

/-- info: 'CertgenBridge.Paper.definition_3_skill_family' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.definition_3_skill_family

/-- info: 'CertgenBridge.Paper.definition_3_skill_limit' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.definition_3_skill_limit

/-- info: 'CertgenBridge.Paper.section_6_1_one_sided' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.section_6_1_one_sided

/-- info: 'CertgenBridge.Paper.section_6_1_beyond' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.section_6_1_beyond

/-- info: 'CertgenBridge.Paper.proposition_12_baseline' does not depend on any axioms -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_12_baseline

/-- info: 'CertgenBridge.Paper.proposition_12_second_moment' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_12_second_moment

/-- info: 'CertgenBridge.Paper.proposition_12_half' does not depend on any axioms -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_12_half

/-- info: 'CertgenBridge.Paper.constant_generator' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.constant_generator

/-- info: 'CertgenBridge.Paper.lemma_2_coupling' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.lemma_2_coupling

/-- info: 'CertgenBridge.Paper.lemma_2' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.lemma_2

/-- info: 'CertgenBridge.Paper.lemma_2_finite' does not depend on any axioms -/
#guard_msgs in
#print axioms CertgenBridge.Paper.lemma_2_finite

/-- info: 'CertgenBridge.Paper.proposition_13' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_13

/-- info: 'CertgenBridge.Paper.proposition_13_direct' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_13_direct

/-- info: 'CertgenBridge.Paper.proposition_13_general_cost' does not depend on any axioms -/
#guard_msgs in
#print axioms CertgenBridge.Paper.proposition_13_general_cost
