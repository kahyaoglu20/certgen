# Changelog

## 4.0.1 — 2026-11-21

A correction to the manuscript's references. The library, the experiments
and every result in `results/` are unchanged from 4.0.0; only the version
number differs in the code.

### Manuscript

Four standard procedures that the text used without citing their source
are now cited where they are used:

- Holm's adjustment of the specification p-values in the benchmark study:
  Holm (1979), *Scandinavian Journal of Statistics* 6, 65–70.
- The permutation test of the rank sum in the copying test: Wilcoxon
  (1945), *Biometrics Bulletin* 1, 80–83, and Mann and Whitney (1947),
  *The Annals of Mathematical Statistics* 18, 50–60.
- Expectation maximisation for the Gaussian-mixture generator in the study
  of trained generators: Dempster, Laird and Rubin (1977), *Journal of the
  Royal Statistical Society, Series B* 39, 1–22.
- The exact interval for the rejection rate of the per-study test, now
  named as the Clopper–Pearson interval: Clopper and Pearson (1934),
  *Biometrika* 26, 404–413.

### Bibliography

- `holm1979`, `wilcoxon1945`, `mann1947`, `dempster1977` and `clopper1934`
  added to `paper/references.bib`. The last four are verified against their
  Crossref DOI records and confirmed by OpenAlex. `holm1979` has no
  registered DOI and Crossref does not index it, so it is checked by hand
  against zbMATH (Zbl 0402.62058) and OpenAlex (W2121044470), which agree
  on author, title, journal, volume, pages and year
  (`tools/verify_bibliography.py`, `docs/bibliography.md`). The
  bibliography now has 121 entries: 110 verified against a primary index
  and 11 checked by hand.

## 4.0.0 — 2026-11-20

A revision in response to a pre-publication review of release 3.3. The
manuscript is now *How Many Samples Does a Generative Evaluation Need?
Resolution Floors, Exact Tests and the Design of Wasserstein Comparisons*.
Several 3.3 procedures were found to be miscalibrated or to answer a
different question than stated; they are replaced, and the evidence for
every replacement is in `results/`.

### Library

- **Exact same-law test.** `permutation_test` and `same_law_test` replace
  the floor test of release 3.3, which compared the observed distance with
  re-splits of the real pool; those re-splits are dependent given the pool,
  and the test over-rejected (`same_law_calibration.json`). The standardiser
  is fitted on real rows outside the reference.
- **Exact moments on the scalar-affine family** (`certgen.moments`):
  `null_moments` estimates the squared floor and the same-law spread from
  disjoint blocks; `affine_statistics`, `affine_d2`, `affine_w2sq`,
  `measurement_bracket` and `dilation_optimum` implement the identity
  D²(X, TY) = λD²(X, Y) + … and its corollaries: the plug-in bias of a
  scalar-affine generator is λφ₂(n), so the plug-in distance rewards
  under-dispersed generators.
- **Detectability and equivalence** (`certgen.inference`):
  `minimum_detectable_shift` (normal and distribution-free versions),
  `minimum_establishable_margin`, `equivalence_test` (assumption-free, and
  debiased) and `plugin_upper_bound`.
- **Comparisons** (`certgen.comparison`): `paired_pilot`, `mdd_at`,
  `required_n_for_difference` (the variance-based rule n* = n₀(MDD/Δ)²) and
  `tail_diagnostic`. `resolvable_effect` and `power_curve`, which
  extrapolated the spread with a constant coefficient of variation, now
  raise an error that names their replacements.
- **Report.** `evaluate` reports both permutation p-values, the debiased
  squared distance D² − (φ₂ᴾφ₂^Q)^½, skill on the squared scale against T0,
  T1 and T2, the dispersion ratio, an interval for W₂ and the copying test.
- **Copying test.** `leakage_test` is an exact rank test of distances to
  the closest reference rows (with an optional cell-stratified version),
  reported with the near-duplicate ratio and the dispersion ratio.
  Concentration raises the near-duplicate ratio as copying does, so an
  excess does not establish copying while its absence argues against it;
  `leakage_reading` words what a flag can and cannot show, and `evaluate`
  uses it. The test speaks to copying only against the generator's
  training rows. The 3.3 screen is retired.
- **Floor law.** A quadratic specification test, chosen by a pre-specified
  rule over the drift test (both are computed); an interval for d_eff and
  whether it contains the discrete-law exponent 4; no hard gate at d_eff = 4;
  a specification envelope for the prescription interval; the two-term
  model `two_term_fit`.
- **Discrepancies.** `w2_squared`, `w2_duals` (exact dual potentials) and
  `clt_variance`; the Sinkhorn divergence; unclipped unbiased energy and
  MMD entries for permutation tests.
- **Encodings.** `NormalScoreTransformer` and `top_row_variance_share`.
- `intrinsic_dimension` reports an undefined slope estimate (NaN, with the
  number of failed re-splits and the reason) instead of raising.
- Fixed: the registry entry `"w2"`, used by the floor functions, was
  `w2_exact`, whose default `max_n = 4000` subsampled every split above
  4000 rows per side with only a warning. It is now `w2_distance`, exact at
  any size. The results of release 3.3 are unaffected: their grids ended at
  4000.
- Fixed: `required_n`, `FloorLaw.required_n_range`, `required_n_sensitivity`
  and the specification envelope raised `OverflowError` when a nearly flat
  profile made the prescription exceed the floating-point range; they now
  return inf, an unbounded prescription.
- Fixed: `w2_duals` could run to its iteration cap on tied data, where
  rounding turns zero-cost cycles into an endless descent; it now stops at
  a tolerance of 1e-12 times the largest cost.
- The level calibration of the prescription interval
  (`INTERVAL_LEVEL_CALIBRATION`, `INTERVAL_COVERAGE_AT_090`) is re-measured
  (`interval_coverage.json`).
- `GATE_SIZE_BY_D_EFF` is replaced by `GATE_SIZE_6PT`, the size of the
  specification tests on exact power-law profiles, and
  `GATE_REJECTION_ON_SMOOTH_LAWS`, their rejection rates on smooth laws by
  law. The floors of such laws bend over a finite grid, so those rates are
  not sizes, and they do not depend on d_eff alone. The old name raises an
  error that names the replacements.

### Evidence

- A pre-specified protocol for twelve public tables and four encodings
  (`experiments/_benchmarks.py`), with screening rules stated in advance.
- New experiments: the scalar-affine identity, the calibration of the
  same-law tests, detectability, equivalence on boundary laws, the copying
  test, the comparison of statistics, the scale of the skill score, the
  variance rule, out-of-sample validation of prescriptions, regimes of
  synthetic laws, the matching constant, the statistical term, direct floor
  ratios, the cost of the plan-pullback bound and a validation on trained
  tabular generators (copula, mixture, VAE and diffusion models, five seeds
  each).
- New figures, drawn from the artifacts by `tools/make_figures.py` like the
  others: an overview of the method, the power of five statistics, the
  floor law on and beyond its fitting grid with the prescription intervals,
  the statistical term against its bracket, and where the time of the
  plan-pullback bound goes.
- Every figure is drawn at the text width and included at that width, in
  the typefaces of the text (STIX for its Times, Computer Modern typewriter
  for the names of tables), and `tools/make_figures.py` refuses to write a
  figure in which a label leaves the page or its panel or touches another
  label, a legend or the data. The tests check the width of every figure
  and that the PDF is newer than each of them.
- Of three supporting simulations that could not fail, two were removed
  (the two-standard-deviation rule and the statistic-scale equivalence
  boundary) and the coverage of the interval under its own model is
  reported as an implementation check only.
- Experiments checkpoint after every task (`_parallel.iter_tasks`), and
  results collected in the order the workers finish are stored in task
  order, so that an artifact does not depend on the timing of the workers.
  `tools/reproduce.py` runs the experiments that record wall times last
  and alone, and checks their processor-independent claims.
- The copying-test study includes strong concentration and local
  over-density, which raise or lower the near-duplicate ratio depending on
  the law; the level of the permutation test is checked for every statistic
  (`inference_checks.py`); the matching-constant check uses four times as
  many replicates; the study of the specification tests on smooth laws
  reports rejection rates (its laws' floors bend over the grid) beside the
  spread of the curvature coefficient across pools.

### Formal verification

- Exactness of the permutation p-values from exchangeability
  (`Exchangeable.lean`), the vanishing covariance behind the translation
  variance (`Moments.lean`), and, in the bridge, the scalar-affine identity
  for assignments (`BridgeAffine.lean`) and a model of the quantile
  interface by the standard Gaussian law (`BridgeGaussian.lean`).
- The quantile interface requires monotonicity on (0, 1) only, so laws
  with full support are models; the bridge's instance is the logistic law.

## 3.3.1 — 2026-10-13

First public release, accompanying the manuscript *How Many Samples Does a
Generative Evaluation Need? Intrinsic Dimension and the Design of
Distributional Comparisons*.

### Library

- The resolution floor of the exact two-sample W₂ distance and its power-law
  fit, with the curvature test for a single exponent, the severity of a
  non-rejection, and the sample-size prescription as an interval with a
  calibrated level.
- Reporting: the floor-corrected skill score against reference generators,
  two-sided floor tests, the null-calibrated leakage screen, the minimum
  detectable difference at a stated power, and equivalence testing.
- Certification: the reference tables r(d, N) for N up to 32 768, the
  calibration of the slope estimate of intrinsic dimension, the
  certification limit in measured units, and the plan-pullback bound.
- A command-line interface (`certgen design | resolve | evaluate | limit`).

### Evidence

- One experiment script per measurement, each writing one artifact to
  `results/`; every number in the manuscript is computed from these
  artifacts by `tools/paper_numbers.py`.
- `tools/reproduce.py` re-runs the experiments in a copy of the project and
  compares every regenerated artifact with the stored one.
- The provenance of the benchmark data: OpenML identifiers, versions and
  checksums of the tables, and digests of every analysed matrix.
- Lean 4 proofs of the formal statements, with their axioms pinned at
  compile time, and a Mathlib bridge that instantiates them over the reals.
- Every reference verified, against a primary bibliographic index and
  OpenAlex, or by hand against its source where no index lists it
  (`docs/bibliography.md`).
- A test suite covering the library, the manuscript's numbers, references,
  figures and PDF, the Lean build records, and the repository itself.
