# Reproducing the results

Everything the manuscript reports is computed from the artifacts in
`results/`, and every artifact is written by one script in `experiments/`
(see [`experiments/README.md`](../experiments/README.md)). This page lists
the steps from a fresh checkout to a rebuilt manuscript.

## Environment

```bash
python -m venv .venv
source .venv/bin/activate                     # Windows: .venv\Scripts\activate
pip install -e ".[dev,figures,experiments]"
```

The library needs only NumPy and SciPy. The extras add scikit-learn and
pandas (benchmark tables from OpenML), PyTorch (the trained-decoder study),
matplotlib (figures), numba (the compiled solver of the larger study of trained generators, which falls back to the library without it), and pytest, pyflakes and certifi (tests and the
bibliography check). Building the manuscript needs a TeX distribution with
`latexmk` or `pdflatex` and `bibtex`; building the proofs needs Lean 4.15.0
through `elan`.

## Checking the stored results

```bash
python -m pytest
```

The suite runs in a few minutes, without network access. Besides the
library, it checks that every number computed from the artifacts appears in
`paper/main.tex` and that every numeric literal there is accounted for, that
the references match their verification records, that the figures were
drawn from the current artifacts, that the compiled PDF is current, and that
the recorded Lean builds certify the current proofs.

## Re-running the experiments

```bash
python tools/reproduce.py                 # offline experiments, two jobs
python tools/reproduce.py --quick         # without the slow ones
python tools/reproduce.py --network       # also the experiments on the OpenML tables
python tools/reproduce.py --network --fresh   # recompute every stored cell, retrain every model
python tools/reproduce.py --network --fresh --work DIR   # the same, resumable
python tools/reproduce.py --network --only NAME --merge results/reproduction_log.json   # update some entries
```

`tools/reproduce.py` copies the project to a temporary directory, runs the
experiments there in five stages (scripts that read the artifacts of
others run after them), and compares every regenerated artifact with the
stored one: numbers to a relative tolerance of 10⁻⁶, every other value
exactly, timing and platform fields excepted; `results/` itself is never
modified. With `--work DIR` the copy and the state of the run stay in DIR, and
the same command continues an interrupted run, repeating only the scripts that
did not finish or failed. A script that fails is run once more in the same run; if it
fails again, the copy is kept with the script's output in `failed/`. The scripts that
train networks run one at a time, because every worker process reserves about 0.9 GB
for PyTorch. Two values below 10⁻¹² count as the same zero and are listed in the log.

The outcome is written to `results/reproduction_log.json`: the options of the
run, the processor, the memory and the library versions, the time of every
script, and for every artifact how it compared, or why the run did not
regenerate it. The committed log joins two runs with `--network --fresh`, listed under
`parts`. The first repeated every experiment of release 5.3.2 from nothing but the
benchmark tables. Six of its 57 scripts failed: the training of the generators stopped,
and the other five need its models. The second run, of release 5.3.3, repeated these six,
the scripts that read their results and the reference tables, and ran the scripts that
5.3.3 added and those that call a function it changed. Five artifacts are outside any
such run, and the log says so:
the bibliography record, the manifest of the figures, the two Lean build
records, and the solves of the reference tables at large N, whose 46 hours under
a memory budget are described below.

Six experiments keep their measured cells in their artifacts and the copy
reuses them unless `--fresh` is given: the reference tables, the benchmark
floor laws, the resolution atlas, the out-of-sample prescriptions and the two
studies of trained generators. The trained models themselves are kept in
`experiments/_cache` and are dropped by `--fresh` as well. From scratch they take about 1.5, 15, 6, 7, 12
and 15 processor hours. Every script with a `--workers` option spreads its tasks
over that many processes (by default half the logical processors, or the
value of the environment variable `CERTGEN_WORKERS`) and writes the same
artifact for every number of workers.

Artifacts that rest on trained networks or on wall times are compared on their conclusions
rather than value by value, and are reported as platform-dependent when their values differ.
Neural-network training is seeded but not bit-identical across
floating-point platforms, which concerns the studies of trained decoders and of
trained generators; and the cost study of the plan-pullback bound
records wall times, so it runs last and alone, and its times describe the
processor it ran on. The claims checked are listed in `tools/reproduce.py`.
The timing of assignments between samples of different laws
(`ot_cost_laws.py`) and that of the design with several generated rows per real row
(`multiple_cost.py`) also run last and alone; their times are not compared.

To regenerate a single artifact in place, run its script, for example

```bash
python experiments/stress_tests.py
```

## The reference tables at large N

The tables at N = 16 384 and 32 768 hold an N × N cost matrix per exact
solve (2.1 GB and 8.6 GB), so `experiments/reference_tables_large_n.py`
runs every cell as its own process under a memory budget and writes one
shard per cell; an interrupted run resumes.

```bash
python experiments/reference_tables_large_n.py run --N 16384 32768 --budget-gb 20 --workers 10 --shards shards/
python experiments/reference_tables_large_n.py collect --shards shards/ --N 16384 32768
python experiments/reference_tables_large_n.py merge
python experiments/reference_tables_large_n.py
python tools/write_library_tables.py
```

The last two commands rebuild the per-cell summary and copy the completed
tables into `certgen/latent.py`; `python tools/write_library_tables.py
--check` confirms that the library and the artifact agree.

## Rebuilding the manuscript

```bash
python tools/make_figures.py
python tools/build_paper.py
```

`python tools/paper_numbers.py` prints every number the manuscript takes
from the artifacts, grouped by section. After a change to an artifact,
`python tests/manuscript_numbers.py` lists every computed number that the
text no longer contains and every numeric literal of the text without a
source.

## Verifying the references

```bash
python tools/verify_bibliography.py             # queries Crossref, arXiv and OpenAlex
python tools/verify_bibliography.py --log       # rewrites docs/bibliography.md
```

The test suite runs the offline comparison of `paper/references.bib` with
the stored records.

## Rebuilding the proofs

```bash
python tools/build_lean.py                      # the Mathlib-free core
python tools/build_lean.py --bridge-dir DIR     # also the Mathlib bridge
```

See [`formal/README.md`](../formal/README.md). The core builds in under a
minute without network access. The bridge is built in DIR, a working copy
of `formal/` whose `bridge/` has been built once with `lake build`, which
fetches Mathlib and its dependencies at the commits of
`bridge/lake-manifest.json` and compiles the part of Mathlib the bridge
imports (`lake exe cache get` downloads it compiled instead).
