# Changelog

## 5.3.3 — 2026-12-30

A third review, of the manuscript of 5.3.2, checked point by point.

### Corrections

- **The paired test under heavy tails.** Its level had been checked on identical copies
  only. Between two different generators at equal distance it rejects a true null in
  27 to 31% of trials on `electricity:E1`, because most samples miss the few rows that
  carry the mean difference. In normal scores the level holds (Section 5.2).
- **Training on new data.** Section 8.2 left out the diffusion model when it reported the
  variance between training splits. At n = 4000 that model's training variance is 0.41
  to 0.49 times the sampling variance on new training rows, against 0.04 from the seed
  alone; for the mixture it is 0.74 to 1.27 against 0.26 to 0.33.
- **The specification envelope** was recommended without its coverage under one pool. It
  covers in 97 to 100% of trials on four laws, but in 54 to 59% on a heavy-tailed one
  (Appendix C.7).
- **Copying.** The copying test had not been run on the training rows of the trained
  generators. No model copies rows verbatim, but the diffusion model lies measurably
  closer to its training rows than to unseen ones (Section 8.3).
- **Certificates.** A guarantee for the law of a decoder needs no Lipschitz constant, as
  the text had said: averaging the plan-pullback bound over draws gives one (Appendix D.3).
- **The tail diagnostic** took the indicators of rare categories for heavy tails. Three
  cells were flagged for them alone; no qualifying cell changes.
- Where optimal potentials are not unique, the standard error of the paired test is too
  large and not too small: a proof (Appendix A) and a measurement (Section 5.2).
- "Generated rows are free" now says what they cost in computing time, and the protocol
  states the replicate counts, the treatment of the floors' noise and of the finite pool.

### Library

- **`holdout_test`** (new): an exact test of whether generated rows lie closer to the
  training rows than to as many real rows that the generator never saw. Unlike
  `leakage_test` it does not react to a generator that is only too concentrated.
- **`tail_diagnostic`** judges the numeric columns only and counts the indicators of
  rare categories apart (`rare_categories`); `numeric` names the numeric columns, and
  `numeric="all"` is the former definition.
- **`plan_pullback_direct`** accepts K prior draws per observation.
- **`tools/reproduce.py`**: `--merge LOG` (new) updates some entries of a complete log. A
  script that fails is run once more, and a run with failures keeps its copy and the output
  of the failed scripts, which the full run of 5.3.2 lost. Experiments that train networks no
  longer run beside each other or beside the one with the largest cost matrices. `--fresh`
  with `--only` drops only what the chosen scripts store, and a zero with rounding error no
  longer counts as a difference.

### Experiments

- New: `pilot_reuse_laws.py`, `envelope_pools.py`, `copying_trained.py`,
  `training_split_large.py`, `level_heavy_tails.py`, `dual_uniqueness.py`,
  `tail_columns.py`, `plan_pullback_law.py` and `multiple_cost.py`. The artifacts of 5.3.2 are unchanged.

## 5.3.2 — 2026-12-29

Three corrections to the software and its records. No conclusion of the
manuscript changes.

### Corrections

- **`EvaluationReport.valid`** was false whenever the copying test flagged the
  sample, although a generator that is only more concentrated than the data is
  flagged as well and the manuscript never reads a flag by itself. It is now
  false only when generated rows are verbatim copies of real rows in a table
  whose held-out rows hardly repeat, `None` (undecided) when a flag comes with an
  excess of near-duplicates or the sample is closer to the reference than
  exchangeable splits, and true otherwise.
- **The sampler of the diffusion models** uses the variance of the forward
  posterior at 100 respaced steps, which loses spread by itself. The manuscript
  now says so and measures it (Section 8.2, Appendix B.8). With the larger variance
  the scale ratio rises from 0.84-0.85 to 0.88-0.94, and on `adult:E1` the
  diffusion model overtakes the mixture and the copula, two comparisons that
  the study leaves open. No resolved comparison changes, and neither do the
  models and their stored results.
- **`tools/reproduce.py --fresh`** reused the trained models and the measurements
  of the second study of trained generators. It now drops them. The manuscript said
  that the script records the hardware, and now it does.

### Library

- **`EvaluationReport.copying`** and **`LeakageReport.reading`** (new): what the
  copying test establishes, one of `certgen.leakage.READINGS`.
- **`python -m certgen evaluate --no-leakage`** (new) skips the copying test.

### Experiments

- New: `sampler_variance.py`.
- `leakage_test.py` records the share of trials with each reading and gains
  generators that repeat frequent categories; its other rows are reproduced
  exactly.
- `tools/reproduce.py` logs the reason for every artifact that no run regenerates, and
  `--work DIR` resumes an interrupted run. The files of 5.3.2 were completed before its
  full run from scratch had ended, and held the log of a quick run; six of the 57
  scripts of the full run then failed, and 5.3.3 repeated them (see
  `docs/reproducing.md`).

## 5.3.1 — 2026-12-29

A second review, of the manuscript of 5.3.0, checked point by point.

### Corrections

- **Training variance.** It was measured on the squared distance, but a
  comparison uses the debiased distance, and a retrained generator changes its
  floor as well. On the debiased scale the largest ratio to the sampling
  variance is 3.9 and not 13.3; Section 8.2, Figure 10 (b), Table 10 and the
  abstract are recomputed. The old values are kept in the results as `raw`.
- **Training runs.** R runs of two procedures on R references give R paired
  differences, so the t test has R - 1 degrees of freedom and not 2 (R - 1).
  The formula also needs a fresh reference for every run; with one reference for
  all runs, no number of them resolves the comparisons left open (Section 8.2).
- **Equivalence margins.** The margins quoted under Table 3 come from a formula
  with the spread at the boundary, which the text now states in place of a
  simpler one that does not give them. Their power is measured.
- **Prescription interval.** Draws whose floor never falls to the target were
  left out; they now count as an unbounded size.

### Library

- **`required_runs`**: R - 1 degrees of freedom; `reference_variance` for runs
  that share one reference.
- **`required_n_for_study`** (new): one size for a study, from the comparison
  that needs the most rows.
- **`required_n_interval`**: `unbounded_fraction` replaces `discard_fraction`.

### Manuscript

- Section 5.2 says what the normal rule costs where optimal potentials are not
  unique; Section 5.1 when unequal residual biases reverse an order, and where
  the projected gap fails.
- Section 4.3 gives the reason for the two-term standard error, checks it on
  every boundary law and adds the computable bound of Theorem 1 (ii) to Table 3.
- Table 7 reports the outcome near the threshold for the pilot on the trained
  models cell by cell, and the text keeps the second study apart from the first.
- Section 8.3 says how to run that pilot: its rows, their reuse, and one size
  for several comparisons.
- Appendix C.2 gives the algorithm of the severity threshold.

### Experiments

- New: `potential_choice.py` and `pilot_reuse.py`.
- `equivalence_test.py`, `training_split.py`, `power_decomposition.py` and
  `rows_needed.py` are extended; `interval_coverage.py` and
  `prescription_pools.py` are rerun with the corrected interval.

## 5.3.0 — 2026-12-29

A review of the manuscript was checked point by point against the code and the
stored results. One claim was wrong in practice and is withdrawn: that the
debiased equivalence test held its level outside its guarantee. It does not for
generators that have lost directions of the data. The other changes add the
measurements the review asked for, correct one formula and complete the
descriptions. No earlier measurement changed.

### Corrections

- **Equivalence.** At the boundary the debiased test accepted generators that
  had collapsed onto fewer dimensions in 33 to 100% of trials, against a
  nominal 5%, and the diagnostics of the report miss a mild collapse. A claim
  of equivalence now rests on the plug-in test or on the upper confidence
  bound (Section 4.3, Table 3, Figure 7).
- **Theorem 2.** Off the scalar-affine family the two corrections for unequal
  sizes differ by the square root of the ratio of the relative floor to the
  scale ratio, not by the ratio.
- **Table 7.** The errors of the predicted power are taken over the sizes above
  500 only, where the replicates are independent of the pilot's; the caption
  said over all sizes.
- **Prescription interval.** Its 90% level was checked with independent errors
  only. With every size of the grid split from one pool, as on data, it covered
  in 34 to 67% of trials on Gaussian laws and in 16 to 25% on a heavy-tailed
  one (Appendix C.7); it is to be reported with the specification envelope. The
  level adjustment, moreover, applies to three of the six cells of Appendix
  C.4, not to all six.
- **Training variance.** One stray run of five makes most of the largest values
  of the autoencoder on `letter` and `adult`; ten further seeds and ten new
  training splits are reported beside them (Section 8.2, Appendix B.8).
- Two cross-references of Appendix C.6 pointed to the wrong section.

### Library

- **`paired_correction_se`** (new): the standard error of the estimated
  correction of a paired difference, to be added in quadrature where Lemma 1
  (ii) does not apply.
- **`required_runs`** (new): training runs that resolve a difference, with t
  quantiles.
- **`CorrectedProfile.projected_gap`** (new): what a drift of the corrected
  distance leaves to the squared distance.
- **`evaluate`**: the lower end of the interval for W₂ carries the error of the
  estimated floors, and the warning on floors that differ by more than a scale
  points to the plug-in test.

### Manuscript

- The normal quantiles of the minimum detectable shift, Theorem 1 (ii) and the
  hypothesis of the copying test are stated with their limits, Proposition 10
  with its fixed correction, Proposition 11 with its signs.
- The power lost near the threshold is decomposed into the spread of the pair
  and the caution of the per-study standard error (Appendix B.9).
- The formulas of the prescription interval and of the specification envelope,
  the protocol of the check at n = 8 000 and the settings of the digits
  autoencoders are given in full.

### Experiments

- `equivalence_test.py` gains the laws that lose directions; its other rows are
  reproduced exactly.
- New: `null_quantiles.py`, `permutation_budget.py`, `prescription_pools.py`,
  `training_split.py` and `power_decomposition.py`.

## 5.2.1 — 2026-12-28

New and redrawn figures. The library, the experiments, the results and the
Lean proofs are those of 5.2.0, and no number of the manuscript changed.

### Manuscript

- **Figure 1** is new: what a measured distance is made of, to scale on one
  benchmark cell at three sample sizes, and the three stages of an
  evaluation, with the pilot on the trained models that fixes n.
- **Five figures are added**, each drawn from stored results that so far
  appeared in tables or text only: the error of the corrected distance where
  the truth is known (Figure 3), the variance at every sample size of Theorem
  1 (Figure 4), more generated than real rows, Theorem 2 (Figure 6), the rows
  that a comparison needs on every table (Figure 9), and where the error of
  the design arises on the sixteen cells of the two studies (Figure 11).
- **The other seven figures are redrawn**: the reward for under-dispersion is
  enlarged (Figure 2), the tests against T2 have a row per statistic (Figure
  5), the resolution atlas shows intervals, the slope of the rule and one
  table across the encodings (Figure 8), generator classes keep their colour
  across panels and figures (Figures 6 and 10), and the cost study states the
  gain of each route (Figure 14).
- The text changes only where it points to a new figure, and in captions.

### Tools

- `make_figures.py` accepts the names of the figures to draw.

## 5.2.0 — 2026-12-24

Two theorems are added: a bound on the variance of the plug-in distance that
holds at every sample size, and the case of more generated than real rows.
The headline result of the study of trained generators is restated where the
sizing rule is actually tested, near its threshold. Prior work on
equivalence testing with this distance, and on the bias of minimising it, is
now cited. No interface is removed and no earlier measurement changed.

### Library

- **`potential_variance_bound`** and **`cantelli_upper_bound`** (new): Theorem
  1 (i) and (ii).
- **`paired_pilot(..., potentials=True)`** (new): the spread from the optimal
  potentials, for a short pilot on trained models.
- **`w2_squared_multiple`** and **`real_rows_saving`** (new): the exact
  distance between n and K n rows, and the saving in real rows of Theorem 2.

### Manuscript

- **Theorem 1** (Section 3.9): Var D² is bounded by the spread of the
  empirical dual potentials at every n and for every law with fourth moments;
  an upper confidence bound without normality; and, for densities bounded
  above and below on a convex body, σ₀² ≤ (C/n)(φ₂(n) + (log n/n)^{2/p}).
- **Theorem 2** (Section 5.3): with m generated rows against n real ones the
  scalar-affine bias stays exact, the bias falls with m for every generator,
  and the real rows needed fall by (ϱ + (1 − ϱ)/K)^{-1}.
- **A second study of trained generators** (Section 8.3, Table 7): five more
  tables with numeric columns and four tables with their categorical columns
  in two encodings, 180 further models, under a protocol recorded before
  training. The rule set from real data alone was calibrated on four of the
  thirteen cells, too optimistic on six and undecided on three. The n^{-1/2}
  extrapolation held on all sixteen cells; the pilot of two
  independent-columns samples did not (0.11 to 13.8 times the spread of the
  trained models). A pilot on the trained models lowered the error of the
  predicted power by 36%, which confirms the exploratory finding of Section
  8.2. The abstract, the introduction, Figure 1, the procedure of Section 6.3
  and the discussion no longer say that a design from real data alone fixes n.
- **Section 8.2**: the mean power 0.966 of the declared
  comparisons is dominated by differences far above the threshold. Near it the
  observed power was 0.81 (0.79 predicted), and 0.72 to 0.99 by table. An
  exploratory re-analysis sizes the comparison from the trained models.
- **Two applications move to appendices**: the floor law as a planning tool
  (Section 5.3 of 5.1.0, Tables and Figures of Sections 7.2 and 7.4,
  Appendices B.8 to B.13) is Appendix C, and the certificates of
  latent-generative models (Section 9 of 5.1.0) are Appendix D. Nothing is
  removed. Propositions 11 to 13 and Lemma 2 keep their numbers, so the names
  of the Lean theorems hold. Sections 10 and 11 become 9 and 10, Appendix B.14
  becomes B.8, and Appendix C, the Lean names, becomes E.
- **The number of rows** (Section 7.3): the rows per side that
  resolve half, a quarter and a tenth of the distance of the
  independent-columns reference on each table, which the paper did not state
  before; the cost of comparing several generators (Section 5.2); the number
  of training runs a comparison of procedures needs (Section 8.2).
- **Coverage** (Section 10): what the evidence does not cover, trained
  generators of categorical columns and evaluations in feature space.
- **Corrections**: the moment test of Proposition 8 is no longer called
  distribution-free in the abstract and introduction (its critical value
  depends on the law; its constants do not); the re-split variance, not its
  standard deviation, is κ times that of the statistic; the potentials of
  P against itself are constant, not quadratic, in the paper's convention;
  the permutation p-values are stochastically larger than uniform.
- **Related work**: Munk and Czado (1998) on testing similarity in the same
  distance; Bellemare et al. (2017) on the bias of minimising a sample
  Wasserstein loss; limit laws for semi-discrete transport and for laws of
  low intrinsic dimension; Räisä et al. (2025) on current metrics.
- **Graduation-project report** (`report/`, new): the manuscript in the format of the
  course MAT 4901E of Istanbul Technical University, in Word and PDF.

### Evidence

- `variance_bound.py`, `unbalanced_design.py`, `rows_needed.py`,
  `trained_generators_more.py` with `_generators_mixed.py` and
  `_fast_duals.py` (new); `_generators.py` treats a column constant in the
  training rows as independent of the others (no stored model changes); `trained_generators.py`
  adds `near_threshold`, `declared_far`, `declared_predicted_power` and
  `second_stage` to its summary; every earlier field is unchanged.

### Formal development

- `BridgeUnequal.lean` (new): Theorem 2 for all sizes `n` and `m`, with the
  joint convexity of W₂² and its transformation under scalar-affine maps for
  general laws.
- `BridgeVariance.lean` (new): Theorem 1 (i) and (ii) for all `n` and `m`.
- `BridgeNullGeometry.lean`, `BridgeNullRate.lean` (new): Theorem 1 (iii) with
  an explicit constant. Two elementary steps, volume computations and a
  Chernoff bound, enter as hypotheses and are proved in the paper.
- In the asymptotic statements of `BridgeBracket.lean` and `BridgeDesign.lean`
  the probability space may change with the sample size; a single space is a
  special case.
- 106 named statements in 19 modules: every theorem, proposition, corollary
  and lemma of the paper has a Lean proof.

## 5.1.0 — 2026-12-05

The equivalence test and the upper confidence bound are no longer called
assumption-free: they need no model of the bias, and their guarantee is
asymptotic, except for laws on a bounded set, where a new bound holds at every
sample size. The sample-size rule is restated with the conditions its proof
uses, and its scope extends to laws on finitely many points and on bounded
sets. The centred estimators of Papp and Sherlock are analysed on the
scalar-affine family and measured. No interface is removed.

### Library

- **`bounded_margin`, `bounded_upper_bound`, `bounded_equivalence_test`**
  (new): for laws on a set of diameter R, the margin R² (log(1/α)/n)^{1/2}
  gives an upper confidence bound for W₂ and an equivalence test that hold at
  every n (McDiarmid's inequality; manuscript Proposition 9 (iii)).
- **`equivalence_test(..., correction_se=0.0)`**: the standard error of an
  estimated correction is added in quadrature; `correction_se_geometric`
  (new) gives it for the geometric correction by the delta method.
- **`pooled_sinkhorn_eps`** (new) and **`permutation_test`**: for the
  Sinkhorn divergence without an explicit `eps`, the regularisation is now
  0.05 times the mean squared distance over the distinct pairs of the pooled
  rows, the same for every relabelling and held fixed across the splits. In
  5.0.0 every split recomputed it from its own cross pairs; both are exact,
  but p-values of the Sinkhorn statistic can differ from 5.0.0.
- `minimum_establishable_margin(mode="plugin")`; `"free"` is accepted as its
  older name. "Assumption-free" is removed from the docstrings, the command
  line, the report and the README; the report's interval states its
  standard error and that its coverage is asymptotic.

### Manuscript

- **Proposition 9** has three parts: (i) the plug-in test and bound,
  asymptotic; (ii) the debiased test with estimated floors, under a stated
  condition on the floor error; (iii) the bound for laws on a bounded set.
  σ̂ is defined (Var u/n + Var v/n + σ̂₀², from the optimal potentials and the
  same-law spread), and so is the boundary-sd column of Table 3. Section 9.4
  no longer calls the bound finite-sample.
- **Proposition 10** states the L² remainders, σ_AB > 0 and the joint limits,
  defines n*(Δ) as the smallest size with MDD ≤ Δ, and gives the limits for a
  fixed pilot size. The pilot of two samples of T1 is called a proxy, and
  Section 8.2 measures where it errs low.
- **Lemma 1** gains (iii), the limit on finite spaces (Sommerfeld and Munk,
  2018, Theorem 4, with the delta method), and (iv), Var Δ̃ ≤ 3R⁴/(2n) at
  every n for laws on a bounded set (Efron–Stein).
- **Corollary 1** gives the biases of the two one-sided centrings,
  (λ − 1)φ₂,P and λ(1 − λ)φ₂,P, and of their hedged maximum; Section 2
  positions the centred estimators of Papp and Sherlock (arXiv:2203.11627).
- Section 4.2: the first and the second part of Theorem 3.3 of del Barrio and
  Loubes, and MDS = o(n^{-1/4}) under the second.
- Sections 3.6–3.7 and 5.3: the weights of the floor-law fit and the error
  variance of the bootstrap are stated, and their consequences measured
  (Appendix B.9, Table 11).
- Section 8.2: the paired inflation formula, the denominator of the analysis
  of variance, F intervals with four degrees of freedom, a block bootstrap
  for the size of the paired test, the cross-fitted declaration (1 838 of
  4 320 half-evaluations, power 0.966), and the finite-population correction.
- Also: Contribution (i) states p ≥ 2; the abstract and Contribution (ii)
  give the minimum detectable translation of a distribution-free test;
  Figure 1 names the inputs of MDS(n); the interval of Section 6.2 truncates
  inside the root; Holm's adjustment and the dashes of Table 5; the 0.81
  threshold is defined in Section 3.5; Appendix B.6 documents the sliced
  numbers and the regularisation; Appendix C accounts for the core names and
  never breaks a name; notation in the proofs of Proposition 12 and Lemma 2.
  Five references are added.
- An acknowledgments section before the appendices declares the use of AI
  assistants in the preparation of the work, the funding (none beyond the
  author's own resources) and the absence of competing interests.

### Evidence

- `centred_estimators.py` (new): the estimators of Papp and Sherlock against
  the geometric correction on the four cases of Table 1 (Section 3.5,
  Appendix B.2).
- `specification_null_tails.py` (new): the bootstrap null of the
  specification tests on heavy-tailed, discrete and mixed laws (Appendix B.9,
  Table 11). On heavy tails the null understates the spread on the full grid.
- `floor_law_sensitivity.py` (new): every benchmark floor law refitted from
  its stored replicates with equal weights, without the largest size and with
  the mean (Section 3.7, Appendix B.9).
- `bounded_bound.py` (new): the bound of Proposition 9 (iii) on the trained
  generators (Section 4.3, Appendix B.14).
- `trained_generators.py --analyse`: the cross-fitted classification, the
  block bootstrap, the finite-population correction, the F intervals and the
  pilot by pair of classes are added; every 5.0.0 field is unchanged.
- `statistic_comparison.py` re-run with the pooled regularisation: no
  rejection count changed.
- `tools/reproduce.py` registers the new experiments and runs a fourth stage.

### Formal verification

`formal/bridge/BridgePaper.lean` pins 88 statements of the paper (18 new),
none with an axiom beyond `propext`, `Classical.choice` and `Quot.sound`. A
new module, `BridgeConcentration.lean`, proves the bounded differences of the
optimal transport cost, of D² and of Δ̃, and from McDiarmid's and the
Efron–Stein inequality (cited) Proposition 9 (iii) and Lemma 1 (iv).
`BridgeDesign.lean` proves Proposition 10 (ii) (the spread, the
extrapolation and n*(Δ), jointly and for a fixed pilot), the step of
Lemma 1 (iii) and MDS = o(n^{-1/4}); `BridgeBracket.lean` Proposition 9 (ii);
`BridgeFamily.lean` the one-sided and hedged corrections. `tests/test_formal.py`
checks that the core names of Appendix C are pinned, and its check of the
names cited by the appendix, which a regular expression had made vacuous,
now runs.

## 5.0.0 — 2026-12-03

The corrected distance gets a named target, with bounds and measurements of
how far it moves with n off the scalar-affine family. The report replaces the
dispersion ratio by two ratios, which is a breaking change of its interface.
The release also adds two further baselines for the comparison of
statistics, sufficient conditions for the linearisation behind the variance
rule, and a characterisation of the scalar-affine family. Every proposition,
corollary and lemma of the manuscript now has a Lean proof.

### Library

- **Breaking: the relative floor and the scale ratio.** `EvaluationReport`
  has `relative_floor` (φ̂₂,Q/φ̂₂,P) and `scale_ratio` (τ̂²_Q/τ̂²_P, the ratio
  of the total variances, from all generated rows), both λ² on the
  scalar-affine family, in place of `dispersion_ratio`. The 4.x
  `dispersion_ratio` was (φ̂₂,Q/φ̂₂,P)^{1/2}, while the 4.x manuscript quoted
  the ratio itself. It stays for one major version as a deprecated property
  that warns and returns its 4.x value. `evaluate` warns when the scale ratio
  is below 0.81 (a contraction by more than 10%), and when the two ratios
  differ by more than a factor of 1.5, in which case the correction is not
  exact and the debiased distance can move with n. `leakage_reading` reads a
  copying flag against the scale ratio. `total_variance`, `SCALE_FLAG` and
  `COMPLEXITY_FLAG` are exported.
- **`corrected_distance_profile`** (new): the corrected distance at two or
  more sizes (by default N/16 and N/4), with standard errors, the drift
  between the smallest and the largest size, and the slope of D² on the
  geometric correction, which is one on the family. It is the debiasing
  check of step 5 of the procedure.
- `certgen/py.typed`, declared in `pyproject.toml`, is now shipped.
- Docstrings: the comparison module states the conditions of the
  linearisation and that the precision of the rule, not its target, is free
  of the dimension.

### Manuscript

- **The target of the corrected distance** (new Section 3.5): θ_n(P, Q) =
  E D² − (φ₂,P φ₂,Q)^{1/2}, equal to W₂² on the scalar-affine family.
  Proposition 6 bounds θ_n − W₂² by the floors: from below by −g_n always,
  and from above by −g_n (1 − C r_n^{1/2}) under the adaptation to the lower
  complexity of Hundrieser, Staudt and Munk (2024), with equality on the
  family. The comparison's target θ_n(A, B) is defined in Section 5.1.
- **Proposition 3** (new): for p ≥ 2 the maps that preserve every optimal
  assignment are exactly y ↦ t + λy with λ ≥ 0.
- **Lemma 1** (new): moments of order 4 + δ and a positive density on the
  interior of the convex support (del Barrio and Loubes, 2019, Theorem 3.3)
  imply the joint linearisation of Assumption A2, and for p ≥ 5 estimated
  floors change the corrected difference by o(n^{-1/2}). A scope sentence
  says that the benchmark tables and the trained generators lie outside
  these conditions.
- "Dimension-free" becomes "whose precision does not depend on the
  dimension"; the procedure reports the relative floor, the scale ratio and
  the drift, and asks that n be stated with every debiased distance.
- The plan-pullback bound leaves the abstract and the contributions; its
  cost study moves to Appendix B.13. The operating characteristics of the
  specification test move to Appendix B.9.
- The arithmetic correction is related to the debiasing of the Sinkhorn
  divergence (Genevay et al., 2018; Feydy et al., 2019; Chizat et al.,
  2020), and the reward for under-dispersion to the minimum expected
  Wasserstein estimator (Bernton et al., 2019). Under-dispersion is cited
  (Salimans et al., 2016) and backed by the trained generators' scale
  ratios. The re-split figure states its condition (a pool of 2n rows) and
  is tied to the practice of reporting a real-data split as a reference
  level (Yang et al., 2024).
- **Which statistic** (Section 4.5): with the two further tests the
  conclusion changes. MMDAgg was at least as powerful as D² on every
  alternative, within Monte Carlo error; the classifier test was weaker
  against translations and changes of dependence. The advantage of D²
  against changes of dependence is over the energy distance, the
  single-bandwidth MMD and sliced W₂, not over an aggregated kernel test, and
  the section now argues for W₂ by its design theory in closed form.
- **Scale** (Sections 3.8 and 11): the time of an exact assignment between
  samples of two different laws, and a hedged sentence on evaluations with
  tens of thousands of rows per side, with the Sinkhorn divergence as the
  natural replacement and its variance rule left untested.
- **High dimension** (Section 5.2, Appendix B.7, Table 8): the precision of
  the variance rule did not depend on the dimension from 8 to 512.
- The acknowledgement is removed.

### Evidence

- `debiasing_known_truth.py` (new): Gaussian laws in d = 8 with exact W₂²,
  on and off the family (Table 1).
- `trained_generators.py`: new stage `scale` (total variance of 20 000 rows
  of every model), the `evaluate` stage re-run with the 5.0 library, and an
  analysis of the corrected distance across the four sizes (drift, slope,
  sign stability, scale ratios; Figure 7(c), Table 6). Every number of the
  4.0.1 manuscript computed from this artifact is unchanged.
- `variance_rule_high_dim.py` (new): the variance rule in dimensions 8 to
  512 and on the `digits` images (Section 5.2).
- `statistic_baselines.py` (new): a classifier two-sample test and MMDAgg on
  exactly the draws of `statistic_comparison.py` (Section 4.5, Figure 3).
  MMDAgg is the authors' NumPy implementation, vendored with its MIT licence
  as `experiments/_mmdagg_np.py`.
- `ot_cost_laws.py` (new): the time of an exact assignment between samples
  of different laws against samples of one law, run alone on an idle
  machine; at n = 4000 in d = 8 it was 5 to 12 times longer, and the ratio
  grew with n.
- `stress_tests.py` re-run for the renamed report fields.
- Section and appendix numbers in the docstrings of the experiments and
  tools follow the 5.0.0 manuscript.

### Formal verification

Every proposition, corollary and lemma of the manuscript has a Lean proof.
`formal/bridge/BridgePaper.lean` names the 70 formal statements after their
numbers (`proposition_3`, `corollary_1_distance`, `lemma_2`, ...) and pins
the axioms of each; none uses an axiom beyond `propext`, `Classical.choice`
and `Quot.sound`. The core pins 61 results. Both projects build without
warnings. New bridge modules:

- `BridgeAssignment.lean`: Proposition 2 in every real inner product space;
  Proposition 3 in dimension at least two, decided by samples of size two;
  and the case of dimension one (every non-decreasing map preserves every
  optimal assignment, and `y ↦ y³` does not transform the costs affinely).
- `BridgeExpectation.lean`: linearity, Cauchy–Schwarz, Minkowski,
  orthogonal sums, subadditivity and Cantelli's inequality for the
  four-law expectation interface.
- `BridgeBracket.lean`: laws, couplings and `W₂²` as an infimum over
  couplings, and the following results:
  - Proposition 5;
  - Proposition 6;
  - Proposition 9, with its asymptotic level and coverage under the
    hypotheses of the statement;
  - `E S² ≤ φ₂(N)` of Proposition 12.
- `BridgeFamily.lean`: Corollaries 1 and 2, with `W₂²(P, T#P)` from a
  mean–spread bound instead of Brenier's theorem, and Proposition 4 with
  `Var D²_v = Var D²_0 + 8 v'Σv/n`.
- `BridgeDesign.lean`:
  - Proposition 8 (level and power by Cantelli);
  - Proposition 10 (the variance of the linear part, Slutsky's step, the
    size);
  - Proposition 11 as derivatives;
  - Lemma 1.
- `BridgeFloor.lean`: Proposition 1 for atomless laws, with Mathlib's
  product measures and Bochner integral.
- `BridgePermutation.lean`: the exchangeability step of Hemerik and Goeman
  behind Proposition 7, which 4.x cited.
- `BridgeSkill.lean`: the debiased skill of Definition 3, which is exact on
  the scalar-affine family at every size, and its limit off the family.
- `BridgeEmpirical.lean`: `D²(X, Y) = W₂²(μ_n, ν_n)` over all couplings of
  the two empirical laws, through Birkhoff's theorem; Lemma 2 and
  Proposition 13 for laws.

Changes to the existing sources:

- The admissibility rule of the core (`Gate.lean`) stated the 4.x rule with
  a threshold on R². It now states the 5.0.0 rule: a decreasing profile
  and a finite p-value of the specification test of at least 0.05.
- The comments of every Lean source use the numbering of the 5.0.0
  manuscript, and `Boundary.lean` states what is proved, what is assumed,
  what is cited and what is measured. The triangle inequality of `W₂`
  between general laws, the rates of the floor and the central limit
  theorems enter the Lean statements as hypotheses.
- `tools/build_lean.py` records the bridge's modules, statements and their
  axioms, and `tests/test_formal.py` checks the following:
  - every name is pinned;
  - only the standard axioms are used;
  - Appendix C of the manuscript lists exactly the names of the index.
- In the manuscript, Section 10 and Appendix C are rewritten. The proof of
  Proposition 3 is shorter and covers dimension one, and the proof of
  Corollary 1 no longer needs Brenier's theorem.

### Bibliography

- `bernton2019`, `feydy2019` and `genevay2018` added and verified (Crossref
  or arXiv, confirmed by OpenAlex). The bibliography now has 124 entries:
  113 verified against a primary index and 11 checked by hand.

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
