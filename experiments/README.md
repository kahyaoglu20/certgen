# Experiments

One script per measurement. Every script writes one artifact to `results/`,
and every number in the manuscript is computed from these artifacts by
`tools/paper_numbers.py`. Run a script from this directory or from the
project root, for example `python experiments/skill_scale.py`.

Runtimes are total processor times on an Intel Core i7-14700HX; scripts with
a `--workers K` option spread their tasks over K processes and give the
same artifact for every K. Scripts marked *network* download the benchmark
tables from OpenML on first use (scikit-learn caches them, and
`_benchmarks.py` caches the encoded pools in `experiments/_cache`);
`plan_pullback_vae.py` and `trained_generators.py` need `torch`.

## The plug-in distance and its floor (Section 3)

| script | artifact | measures | runtime |
| --- | --- | --- | --- |
| `affine_moments.py` | `affine_moments.json` | the scalar-affine identity, the exact bias on the family, the errors of the two debiasing corrections, the translation variance and the optimal dilation | 15 min |
| `debiasing_known_truth.py` | `debiasing_known_truth.json` | on Gaussian laws with exact W₂, on and off the scalar-affine family: the bias of the plug-in distance, the geometric and the arithmetic corrections, the target of the corrected distance, the relative floor, the scale ratio and the slope of D² on the correction | 11 h |
| `centred_estimators.py` | `centred_estimators.json` | on the same Gaussian cases, the centred and hedged estimators of Papp and Sherlock against the geometric and arithmetic corrections and the plug-in distance, from the same four distances per replicate; Corollary 1's one-sided biases on the dilation | 12 h |
| `same_law_calibration.py` | `same_law_calibration.json` | the finite-pool factor κ, and the size of the replicate test of release 3.3 and of the permutation test, by ratio of pool size to n | 3 h |
| `regime_laws.py` | `regime_laws.json` | floor laws, exponent intervals, specification tests and two-term fits on sixteen synthetic laws | 2 h |
| `matching_constants.py` | `matching_constants.json` | the constant of the random matching problem on the unit square, a check of the exact solver | 30 min |
| `copula_examples.py` | `copula_examples.json` | the running copula example; unbiased statistics and sliced W₂ | 5 min |
| `slope_estimator_bias.py` | `slope_estimator_bias.json` | bias of the slope dimension estimate on isotropic Gaussians | 3 min |
| `variance_bound.py` | `variance_bound.json` | the variance bound of Theorem 1 over the variance of D² for ten pairs of laws, the same for the plug-in variance of the limit theorem, and the order of the null spread in n | 1.5 h |
| `ot_cost.py` | `ot_cost.json` | wall time of one exact two-sample W₂ | 1 min |
| `ot_cost_laws.py` | `ot_cost_laws.json` | wall time of one exact W₂ between samples of two different laws against samples of one law (run on an otherwise idle machine) | 3 min |

## Tests (Section 4)

| script | artifact | measures | runtime |
| --- | --- | --- | --- |
| `detectability.py` | `detectability.json` | the minimum detectable shift against the measured power of the oracle and the permutation tests | 4 h |
| `null_quantiles.py` | `null_quantiles.json` | skewness of the same-law distance, and the level and the power at the minimum detectable shift with normal quantiles, on seven laws | 5 min |
| `equivalence_test.py` | `equivalence_test.json` | level of the plug-in and the debiased equivalence tests on boundary laws, among them laws that have lost directions of the data; how often the report's diagnostics flag those; coverage of the upper confidence bound and of the computable bound of Theorem 1 (ii); the standard error against the spread; power at the smallest margins | 1 h |
| `leakage_test.py` | `leakage_test.json` | level and power of the copying test, and its reading under concentration and over-density | 1.5 h |
| `statistic_comparison.py` | `statistic_comparison.json` | power of the permutation test with W₂, energy, MMD, sliced W₂ and the Sinkhorn divergence | 3 h |
| `statistic_baselines.py` | `statistic_baselines.json` | power of a classifier two-sample test and of MMDAgg on exactly the draws of `statistic_comparison.py` (network) | 12 h |
| `permutation_budget.py` | `permutation_budget.json` | power of the permutation test with D² at 19 and at 199 permutations, on the draws of `statistic_comparison.py` | 45 min |
| `inference_checks.py` | `inference_checks.json` | shared random numbers across the grid; coverage of the exponent interval; level of the permutation test for every statistic | 2 min |
| `stress_tests.py` | `stress_tests.json` | memorisation, ties and curvature through `certgen.evaluate` | 2 min |

## Comparing generators and planning sample size (Section 5)

| script | artifact | measures | runtime |
| --- | --- | --- | --- |
| `variance_rule.py` | `variance_rule.json` | scaling of the paired spread with n on the atlas and beyond it on the large tables; accuracy of the n^(-1/2) rule (network) | 2 h |
| `dual_uniqueness.py` | `dual_uniqueness.json` | the per-study standard error against the spread, and the level of the paired test, on laws with finite support whose optimal potentials are not unique, and on a control | 1 h |
| `level_heavy_tails.py` | `level_heavy_tails.json` | the level of the paired test between two different generators at equal distance, on tables whose extreme rows carry the spread, on their normal scores and on two synthetic laws (network) | 1 h |
| `multiple_cost.py` | `multiple_cost.json` | wall time of the distance with four generated rows per real row against the equal design that resolves the same difference (network; run on an otherwise idle machine) | 5 min |
| `potential_choice.py` | `potential_choice.json` | the per-study standard error from optimal potentials at the two ends of their set, on the trained generators of all sixteen cells (network) | 1 h |
| `variance_rule_high_dim.py` | `variance_rule_high_dim.json` | the paired spread against n for Gaussian laws in dimensions 8 to 512 and on the `digits` images | 6 h |
| `unbalanced_design.py` | `unbalanced_design.json` | the paired spread and the level of D² with one, two and four generated rows per real row for trained models, against the prediction of Theorem 2, and the saving in real rows from the stored potentials of the trained-generator study (network) | 2 h |
| `specification_null_tails.py` | `specification_null_tails.json` | the same calibration as `curvature_test_size.py` on heavy-tailed (Student-t₃, lognormal), discrete (625 atoms) and mixed laws | 16 h |
| `floor_law_sensitivity.py` | `floor_law_sensitivity.json` | refits of every benchmark floor law from its stored replicates with equal weights, without the largest size and with the mean of D: changes of the exponent and of qualification | seconds |
| `curvature_test_power.py` | `curvature_test_power.json` | power of the drift and quadratic specification tests, and the pre-specified choice between them | 10 min |
| `curvature_test_size.py` | `curvature_test_size.json` | rejection rates of both specification tests on smooth laws in the regime of the benchmark study (sizes only where the floor is a power law over the grid), and the spread of the curvature coefficient across pools against the bootstrap null | 10 h |
| `interval_coverage.py` | `interval_coverage.json` | coverage and level calibration of the prescription interval, under misspecification with the envelope, and on the benchmark cells | 1.5 h |
| `prescription_pools.py` | `prescription_pools.json` | coverage of the prescription interval over independent pools, with the grid sizes sharing one pool and with independent replicates | 2 h |
| `envelope_pools.py` | `envelope_pools.json` | coverage of the specification envelope on the pools of `prescription_pools.py` | 3 h |
| `severity.py` | `severity.json` | severity thresholds of the benchmark cells with their combined interval | 15 min |
| `half_fit_ranges.py` | `half_fit_ranges.json` | agreement of the half-grid prescriptions | seconds |
| `prescription_validation.py` | `prescription_validation.json` | the floor measured at the edge of and beyond the fitting grid on rows outside the pool, against the floor law and its interval, and the range of those rows (network) | 7 h |

## Reporting (Section 6)

| script | artifact | measures | runtime |
| --- | --- | --- | --- |
| `skill_scale.py` | `skill_scale.json` | the release-3.3 and squared-scale skill ratios of generators at a known distance | 15 min |
| `reporting_endpoints.py` | `reporting_endpoints.json` | the report of `certgen.evaluate` on reference generators and fresh draws | 2 min |

## The benchmark study (Section 7)

| script | artifact | measures | runtime |
| --- | --- | --- | --- |
| `benchmark_sources.py` | `benchmark_sources.json` | OpenML identifiers, versions and checksums of the tables; digests of every encoded pool (network) | 1 min |
| `benchmark_diagnostics.py` | `benchmark_diagnostics.json` | dependence and integer structure of the numeric columns (network) | seconds |
| `tail_index.py` | `tail_index.json` | tail index and top-row variance share of every cell and of reference laws (network) | seconds |
| `tail_columns.py` | `tail_columns.json` | the tail diagnostic of every cell over all columns and over the numeric columns only, with the indicators of rare categories apart (network) | 1 min |
| `benchmark_floor_laws.py` | `benchmark_floor_laws.json` | floor laws, screening statistics and same-law moments of every candidate cell under the pre-specified protocol (network) | 15 h |
| `resolution_atlas.py` | `resolution_atlas.json` | the resolution atlas on the squared scale (network) | 6 h |
| `rows_needed.py` | `rows_needed.json` | the real rows per side that resolve half, a quarter and a tenth of the distance of T1 on every cell, the training runs that resolve the differences between trained classes, and the rows that a correction for multiple comparisons costs | seconds |

## Trained generators (Section 8)

| script | artifact | measures | runtime |
| --- | --- | --- | --- |
| `trained_generators.py` | `trained_generators.json`, `trained_generators_raw.json` | predicted against observed spread, size and power of comparisons of trained tabular generators; training against sampling variance (network) | 12 h |
| `trained_generators_more.py` | `trained_generators_more.json`, `trained_generators_more_raw.json` | the same study on five further tables with numeric columns and on four tables with their categorical columns in two encodings, under a protocol whose digest was recorded before training (network) | 15 h |
| `sampler_variance.py` | `sampler_variance.json` | the diffusion models of the first study sampled with the other reverse variance and with every step: scale ratio, relative floor and debiased distance against those of the study, on the same random draws; and the spread that the sampler loses by itself, exactly (network) | 9 h |
| `training_split.py` | `training_split.json` | training variance between training splits and between the seeds of one split, against the sampling variance (network) | 4 h |
| `training_split_large.py` | `training_split_large.json` | the same for the mixture and the diffusion model at n = 4000 (network) | 3 h |
| `copying_trained.py` | `copying_trained.json` | the copying test on the training rows of every trained generator and on unseen rows, the exact test of training against held-out rows, and the level and power of that test where the truth is known (network) | 2 h |
| `pilot_reuse_laws.py` | `pilot_reuse_laws.json` | the study of `pilot_reuse.py` on seven laws with heavy tails, atoms and mixed columns, among them the rows of three tables, with n at most N/4, and with a target read off the pilot (network) | 5 h |
| `pilot_reuse.py` | `pilot_reuse.json` | level and power of a comparison at the size its pilot chose, with the final reference drawn from the rows of the pilot or from others, where the truth is known | 40 min |
| `power_decomposition.py` | `power_decomposition.json` | from the stored replicates of both studies: the power near the threshold decomposed into the spread of the pair and the conservatism of the per-study standard error; the error of the estimated correction; the projected gap of every comparison and whether two projections agree; the rows that the widest pair needs | seconds |
| `bounded_bound.py` | `bounded_bound.json` | the upper confidence bound of Proposition 9 (iii) for laws on a bounded set against the asymptotic one, on the trained generators at n = 4000 (network) | seconds |

## Certificates (Appendix D)

| script | artifact | measures | runtime |
| --- | --- | --- | --- |
| `statistical_term.py` | `statistical_term.json` | the statistical term computed by semi-discrete transport against its bracket | 4 h |
| `direct_floor_ratios.py` | `direct_floor_ratios.json` | direct floor ratios of the benchmark cells against the isotropic table | seconds |
| `plan_pullback_vae.py` | `plan_pullback_vae.json` | tightness of the plan-pullback bounds on trained VAE decoders | 3 min |
| `plan_pullback_law.py` | `plan_pullback_law.json` | the plan-pullback bound averaged over prior draws, a bound on the distance to the law of the decoder, with one, two and four draws per observation | 10 min |
| `plan_pullback_cost.py` | `plan_pullback_cost.json` | wall time of each step of the exact output-space distance and of the plan-pullback bound, for a saturating and a linear decoder (run on an otherwise idle machine) | 24 min |
| `reference_tables.py` | `reference_tables.json` | floor ratio r(d, N) and slope-estimate calibration on isotropic Gaussians, N ≤ 8 192, and the crossings r = 1 | 1.4 h |
| `reference_tables_large_n.py` | `reference_tables_large_n.json`, `reference_tables_large_n_solves.json` | the same tables at N = 16 384 and 32 768 under a memory budget | 46 h |
| `two_sample_vs_one_sample.py` | `two_sample_vs_one_sample.json` | two-sample against one-sample distance | 4 min |
| `transfer_smooth_laws.py` | `transfer_smooth_laws.json` | transfer of the tables to anisotropic, factor and manifold laws | 10 s |
| `transfer_probe.py` | `transfer_probe.json` | transfer to heavy-tailed, lattice and mixed laws | 10 s |

## Dependencies between scripts

`severity.py`, `half_fit_ranges.py`, `direct_floor_ratios.py`,
`interval_coverage.py`, `prescription_validation.py` and `variance_rule.py`
read `benchmark_floor_laws.json`, and so does `floor_law_sensitivity.py`;
`variance_rule.py` and `trained_generators.py` read `resolution_atlas.json`;
`rows_needed.py` reads `resolution_atlas.json` and `trained_generators.json`;
`bounded_bound.py` reads `trained_generators.json`;
`potential_choice.py` and `copying_trained.py` read the models that both studies store;
`training_split_large.py` reads the models of `training_split.py`; `envelope_pools.py`
reads `prescription_pools.json`; `tail_columns.py` reads `benchmark_floor_laws.json`;
`multiple_cost.py` reads `unbalanced_design.json`, `ot_cost.json` and the models of
`trained_generators.py`;
`sampler_variance.py` reads `trained_generators.json`, its raw measurements and
its models;
`power_decomposition.py` reads the raw measurements of both studies of trained
generators and `trained_generators_more.json`; `permutation_budget.py` repeats
the draws of `statistic_comparison.py`;
`unbalanced_design.py` reads `trained_generators_raw.json` and the models that
`trained_generators.py` stores;
`prescription_validation.py` reads `severity.json`; `statistic_baselines.py`
reads `statistic_comparison.json`. The helper modules are
`_benchmarks.py` (tables, encodings, pools and the pre-specified protocol),
`_generators.py` (the four trained generators), `_generators_mixed.py`
(their counterparts for numeric and categorical columns), `_fast_duals.py`
(the exact distance and the potentials of the library, compiled with numba), `_gaussian.py` (exact W₂
between Gaussian laws), `_parallel.py` (deterministic parallel execution),
`_artifacts.py` (reading and writing artifacts) and `_mmdagg_np.py` (the
NumPy implementation of MMDAgg by its authors, vendored under its MIT licence).

Neural-network training is seeded but not bit-identical across
floating-point platforms; `python experiments/plan_pullback_vae.py --out
NAME.json` writes a rerun beside the reference artifact for comparison.
