# certgen

> **Preprint — work in progress.** The manuscript in `paper/` is a draft
> prepared for submission to the *Journal of Machine Learning Research*. It has not yet
> been peer-reviewed or reviewed by my advisor, and its methods, results and wording may
> change. Please cite it as a preprint.

[Manuscript (PDF)](paper/main.pdf) · [Graduation-project report (PDF)](report/MAT4901E_Report_Kahyaoglu.pdf) · [Project page](https://kahyaoglu20.github.io/#certgen) · [Portfolio](https://kahyaoglu20.github.io)

**Exact tests, detectable differences and sample-size design for evaluations
of generative models based on the 2-Wasserstein distance.**

A generative model is usually judged by the W₂ distance between a generated
sample and a sample of real data. That number is a measurement: it is biased
upward by the *resolution floor* (the distance between two independent
samples of the same law), and it fluctuates. `certgen` answers the questions that precede the
reading of such a measurement:

- **Is a generator distinguishable from the data?** An exact pooled
  permutation test, and the smallest shift it detects at a stated level and
  power.
- **Which differences between two generators can an evaluation resolve, and
  how many samples does it need?** A paired design whose minimum detectable
  difference falls as n^(-1/2) whatever the dimension, sized from a pilot at
  one size: on reference generators for a first order of magnitude, then on the
  trained models (`paired_pilot(..., potentials=True)`). The precision does not depend on the dimension; the quantity the
  comparison resolves can, and it is stated with the size.
- **Do more generated rows help?** Yes, and they are free. With K generated
  rows per real row the bias falls for every generator, and the real rows a
  comparison needs fall by 1 / (rho + (1 - rho) / K), rho the share of the
  shared reference in its variance (`w2_squared_multiple`,
  `real_rows_saving`).
- **How variable is the distance?** `potential_variance_bound` estimates,
  from the dual potentials of one evaluation, a bound of its variance that
  holds at every sample size and for every law with fourth moments, atoms
  included; `cantelli_upper_bound` turns it into an upper bound for W₂
  without a normal approximation.
- **What does a distance mean?** The floor is the bias, and for generators
  that rescale or shift the data law it is exactly λ times the squared floor:
  the plug-in distance rewards under-dispersed generators. `certgen` reports a
  debiased squared distance, skill against reference generators, an upper
  confidence bound for W₂ that needs no model of the bias (asymptotic, or
  finite-sample for laws on a set of known diameter) and a two-sided interval.
  Off that family the debiased distance estimates a target that can move with
  n; the report gives the relative floor and the scale ratio, which agree on
  the family, and `corrected_distance_profile` measures the drift and
  projects the gap that is left. Claim that a generator is close to the data
  only with the plug-in test or the upper bound: the debiased equivalence test
  accepted generators that had lost directions of the data in 33 to 100% of
  trials at its boundary.
- **Is the sample copied from the data?** An exact rank test of distances to
  the closest training rows, with the near-duplicate ratio and the scale
  ratio that say what a flag can and cannot mean. A flag alone never makes a
  report invalid: `copying` states what the test establishes, and `valid` is
  false only for verbatim copies and undecided where the closest rows have to be
  inspected. Leave the test out (`leakage=False`, or `--no-leakage` on the
  command line) when the real rows are not the generator's training rows.
- **What can a certificate prove at N observations?** A bracket of the
  statistical term of latent-generative certificates by the floor at size N
  (Appendix D of the manuscript).

The methods, their operating characteristics, a pre-specified study on
public tabular benchmarks and a validation on trained tabular generators are
described in the accompanying manuscript, *How Many Samples Does a Generative
Evaluation Need? Resolution Floors, Exact Tests and the Design of Wasserstein
Comparisons* (`paper/main.pdf`).

## Installation

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e .                     # the library: numpy and scipy only
pip install -e ".[dev,figures,experiments]"   # tests, figures, all experiments
```

## Usage

```python
import certgen as cg

# Before any model is trained: what can an evaluation with 500 rows per side resolve?
m = cg.null_moments(X_real, n=500)          # squared floor and same-law spread
print(m.summary())
print("smallest detectable shift:", cg.minimum_detectable_shift(m))

# Comparing two generators: a first pilot of two independent-columns samples
# (repeat it on the trained models, with potentials=True, before fixing n).
t1 = cg.t1_sampler(X_real)
pilot = cg.paired_pilot(X_real, t1, t1, n=500, n_rep=10)
print("minimum detectable difference at n = 2000:", cg.mdd_at(pilot, 2000))
print("rows per side for a difference of 0.05:", cg.required_n_for_difference(pilot, 0.05))
print(cg.tail_diagnostic(X_real))           # the rule needs fourth moments (numeric columns)

# Where the level of the bias matters: the floor law and its specification test.
law = cg.fit_floor_law(X_real)
print(law.summary())

# After training: the report of one generated sample.
report = cg.evaluate(X_real, X_generated, n_per_side=500)
print(report.summary())    # permutation p-values, debiased distance, skill, interval, copying

# Off the scalar-affine family the debiased distance can move with n: check it.
prof = cg.corrected_distance_profile(X_real, X_generated)
print(prof.summary())      # debiased distance at n/4 and n, drift and its standard error
```

Copying is a question about the training rows. `cg.leakage_test(X_train, X_generated)`
asks whether generated rows lie closer to them than fresh data does, which a generator that
is only too concentrated does as well. With as many real rows that the generator never saw,
`cg.holdout_test(X_train, X_holdout, X_generated)` tells the two apart by an exact test.

The same functions are available on the command line:

```bash
certgen design real.csv --n 2000 --delta 0.05     # floor, detectability, sizing
certgen test real.csv generated.csv               # exact same-law permutation test
certgen compare real.csv a.csv b.csv --n 1000     # paired comparison of two generators
certgen evaluate real.csv generated.csv           # the full report
certgen limit 4096 --dhat 12.3                    # reference-table limit for certificates
```

The floor law `C n^(-1/d_eff)` plans the level of the bias and is inverted
only where its specification test does not reject a single exponent;
`FloorLaw.required_n_range` otherwise shows how far the half-grid
prescriptions disagree. The size of a comparison comes from the variance
rule, which does not need the floor law.

## Repository

| folder | contents |
| --- | --- |
| `certgen/` | the library |
| `experiments/` | one script per measurement reported in the manuscript; see [`experiments/README.md`](experiments/README.md) |
| `results/` | the measured artifacts, one JSON file per experiment |
| `paper/` | the manuscript (`main.tex`, `references.bib`, `figures/` and `main.pdf`) |
| `report/` | the same work as a graduation-project report (MAT 4901E, Istanbul Technical University), in Word and PDF |
| `formal/` | Lean 4 proofs of every theorem, proposition, corollary and lemma of the manuscript, with the hypotheses of each stated, indexed by statement number in `formal/bridge/BridgePaper.lean`; see [`formal/README.md`](formal/README.md) |
| `tools/` | builds of the manuscript's numbers, figures and PDF, the Lean build, the bibliography verification and the reproduction run |
| `tests/` | the test suite |
| `docs/` | [reproducing the results](docs/reproducing.md), [maintaining the project](docs/maintaining.md) and the [bibliographic verification](docs/bibliography.md) |

## Verification

```bash
python -m pytest                    # library, manuscript, Lean records, repository
python tools/reproduce.py           # re-run every offline experiment and compare
```

The test suite checks the library's behaviour; that every number in the
manuscript is computed from an artifact and every numeric literal in it is
accounted for; that every reference is verified, in two bibliographic
indexes or by hand against its source;
that every figure is drawn from the current artifacts; and that the recorded
Lean builds certify the current proofs. `tools/reproduce.py` re-executes the
experiments in a copy of the project and compares every regenerated artifact
with the stored one. See [`docs/reproducing.md`](docs/reproducing.md).

## Scope

The framework uses W₂ for its design theory: the minimum detectable shift,
the sample size of a comparison and the exact bias on the scalar-affine
family follow in closed form from the floors, and the upward bias of its
plug-in estimator is what the floor measures. In power, among the
statistics the manuscript compares, its permutation test is far more
powerful against changes of dependence than the energy distance, the MMD
with a single bandwidth and sliced W₂, but the aggregated kernel test MMDAgg
was at least as powerful on every alternative tested. It ranks no
generators. Sizing a comparison before any model is
trained gives the spread to an order of magnitude at best, and the rows, which
go with its square, to two: on 240 trained generators and
sixteen encoded tables the n^(-1/2) rule held on every table, but the pilot on
real data misjudged the spread of the trained models by factors from 0.11 to
13.8. Fix n from a pilot of about ten replicates on the trained models. Where
`tail_diagnostic` flags a table, compare generators in normal scores: on raw columns
whose variance sits in a few rows the paired test does not hold its level. The copying test
protects the validity of a fidelity statement and is not a privacy
guarantee. Training variance, which a design from real data cannot see, is
measured in the manuscript's study of trained generators but not predicted.

The latent-generative certificates discussed are those of Dao et al. (2023),
Lee et al. (2025) and Mbacke et al. (2023); the rate of the floor is that of
Weed and Bach (2019). [`CHANGELOG.md`](CHANGELOG.md) describes the current
release.
