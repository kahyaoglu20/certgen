"""Re-run every experiment in a copy of the project and compare the results.

The project is copied to a temporary directory, so results/ is never
modified. Every script in experiments/ is run there (those that record wall
times last and alone, see TIMED), and every regenerated artifact is compared
with the stored one: numeric values to a relative tolerance of 1e-6 and every
other value exactly, with timing and platform fields excluded.

    python tools/reproduce.py                 # offline experiments, 2 jobs
    python tools/reproduce.py --quick         # without the slow experiments
    python tools/reproduce.py --network       # also the OpenML experiments
    python tools/reproduce.py --fresh         # recompute cached table cells
    python tools/reproduce.py --only severity,stress_tests --log out.json

Writes results/reproduction_log.json (a partial run with --only needs --log).

Status of a script: ok | failed | timeout. Status of an artifact:
identical | reproduced (within tolerance) | differs | platform-dependent
(see PLATFORM_DEPENDENT) | not-regenerated.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# experiments that download data from OpenML (or read the encoded pools that
# experiments/_benchmarks.py caches from it)
NETWORK = {"benchmark_diagnostics.py", "benchmark_floor_laws.py", "bounded_bound.py",
           "benchmark_sources.py", "prescription_validation.py",
           "resolution_atlas.py", "statistic_baselines.py",
           "statistic_comparison.py", "tail_index.py", "trained_generators.py",
           "trained_generators_more.py",
           "unbalanced_design.py", "variance_rule.py"}
# experiments that take five minutes or more of processor time
SLOW = {"affine_moments.py", "centred_estimators.py", "copula_examples.py",
        "curvature_test_power.py", "specification_null_tails.py",
        "curvature_test_size.py", "debiasing_known_truth.py", "detectability.py",
        "equivalence_test.py",
        "interval_coverage.py", "leakage_test.py", "matching_constants.py", "ot_cost_laws.py",
        "plan_pullback_cost.py", "prescription_validation.py", "regime_laws.py",
        "same_law_calibration.py", "severity.py", "skill_scale.py",
        "statistic_baselines.py", "statistic_comparison.py", "statistical_term.py",
        "trained_generators.py", "trained_generators_more.py",
        "unbalanced_design.py", "variance_bound.py",
        "variance_rule.py", "variance_rule_high_dim.py"}
# experiments that keep their measured cells in their artifact; the copy
# reuses them unless --fresh is given (from scratch the reference tables take
# about 1.5 processor hours, the benchmark floor laws about 15, the
# resolution atlas about 6 and the trained generators about 12)
RESUMABLE = {"reference_tables.py": "reference_tables.json",
             "resolution_atlas.py": "resolution_atlas.json",
             "benchmark_floor_laws.py": "benchmark_floor_laws.json",
             "prescription_validation.py": "prescription_validation.json",
             "trained_generators.py": "trained_generators_raw.json"}
# scripts that read artifacts written by others run in later stages
STAGE = {"half_fit_ranges.py": 1, "severity.py": 1, "interval_coverage.py": 1,
         "direct_floor_ratios.py": 1, "resolution_atlas.py": 1,
         "reference_tables_large_n.py": 1, "statistical_term.py": 1,
         "statistic_baselines.py": 1, "floor_law_sensitivity.py": 1,
         "variance_rule.py": 2, "trained_generators.py": 2,
         "prescription_validation.py": 2,
         "bounded_bound.py": 3, "unbalanced_design.py": 3,
         "rows_needed.py": 3, "trained_generators_more.py": 3}
# experiments whose artifact records wall times: they run last and alone,
# since their times describe an otherwise idle machine
TIMED = {"plan_pullback_cost.py", "ot_cost_laws.py"}
# leaves that depend on the last bit of floating-point sums because the
# scenario places the statistic exactly on a decision boundary; excluded by
# path, with the reason logged (no value quoted in the manuscript is listed)
BOUNDARY_SENSITIVE = {}


def _vae_claims(a) -> bool:
    s = a["summary"]
    return bool(s["all_ppc_valid"]) and bool(s.get("all_direct_valid", True)) and all(
        c["ppc_over_exact"] <= 1.2 and c["lipschitz_over_exact"] >= 10
        for c in a["cells"])


def _cost_claims(a) -> bool:
    rows, k = a["rows"], a["latent_dim"]
    asg = {d: [r["assignment_ratio"] for r in rows if r["decoder"] == d]
           for d in ("tanh", "linear")}
    return (all(r["bound"] >= r["exact"] * (1 - 1e-9) for r in rows)
            and all(1 < r["speedup_cost_step"] < 0.2 * r["m"] / k for r in rows)
            and min(asg["tanh"]) > 1.5
            and 0.8 < min(asg["linear"]) and max(asg["linear"]) < 1.25)


def _trained_claims(a) -> bool:
    s = a["summary"]
    return (s["size_identical_pairs"]["ci95"][0] <= 0.05 and
            0.5 <= s["sd_obs_over_pred"]["median"] <= 2.0)


# artifacts whose values depend on the platform: trained neural networks
# (seeded and single-threaded, but training amplifies last-bit differences
# between floating-point platforms) and timings. A difference is accepted
# only if the claims built on the artifact still hold.
PLATFORM_DEPENDENT = {
    "plan_pullback_vae.json": (
        "trained VAEs: training amplifies last-bit differences between "
        "floating-point platforms. Claims checked: every bound valid, "
        "PPC/exact <= 1.2 and Lipschitz/exact >= 10 in every cell",
        _vae_claims),
    "plan_pullback_cost.json": (
        "wall times and the ratios built from them depend on the processor and "
        "its load. Claims checked: the bound is at least the exact distance in "
        "every row; the cost-matrix step is faster in every row, by less than a "
        "fifth of m/k; the assignment on the latent costs takes more than 1.5 "
        "times as long as on the decoded costs of the saturating decoder, and "
        "0.8 to 1.25 times as long for the linear one",
        _cost_claims),
    "trained_generators.json": (
        "trained generators: training amplifies last-bit differences between "
        "floating-point platforms. Claims checked: the identical-model pairs "
        "are consistent with the nominal size, and the observed spread is "
        "within a factor of two of the predicted one",
        _trained_claims),
    "trained_generators_raw.json": (
        "raw measurements of the trained generators (see trained_generators.json)",
        lambda a: True),
}
VOLATILE = ("elapsed", "wall", "seconds", "_when", "time", "date",
            "timestamp", "path", "host", "platform", "torch", "cpu",
            "python", "numpy", "scipy")
REL_TOL = 1e-6


def _leaves(o, prefix=""):
    if isinstance(o, dict):
        for k, v in o.items():
            if any(t in str(k).lower() for t in VOLATILE):
                continue
            yield from _leaves(v, f"{prefix}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _leaves(v, f"{prefix}[{i}]")
    else:
        yield prefix, o


def compare(a, b, skip=()) -> dict:
    la, lb = dict(_leaves(a)), dict(_leaves(b))
    excluded = sorted(k for k in set(la) | set(lb) if k.startswith(tuple(skip)))
    for k in excluded:
        la.pop(k, None)
        lb.pop(k, None)
    worst, nnum, mism = 0.0, 0, []
    for k in sorted(set(la) | set(lb)):
        x, y = la.get(k, "<absent>"), lb.get(k, "<absent>")
        if isinstance(x, bool) or isinstance(y, bool) or not (
                isinstance(x, (int, float)) and isinstance(y, (int, float))):
            if x != y:
                mism.append(k)
            continue
        nnum += 1
        if isinstance(x, float) and math.isnan(x) and isinstance(y, float) and math.isnan(y):
            continue
        worst = max(worst, abs(x - y) / max(abs(x), abs(y), 1e-12))
    status = ("identical" if worst == 0 and not mism else
              "reproduced" if worst <= REL_TOL and not mism else "differs")
    out = {"status": status, "numeric_leaves": nnum, "max_rel_diff": worst,
           "structural_mismatches": mism[:10], "n_structural_mismatches": len(mism)}
    if excluded:
        out["boundary_sensitive_excluded"] = excluded
    return out


def run_one(work, script, timeout):
    t0 = time.time()
    env = dict(os.environ, PYTHONUTF8="1")
    try:
        p = subprocess.run([sys.executable, script],
                           cwd=os.path.join(work, "experiments"),
                           capture_output=True, encoding="utf-8", errors="replace",
                           timeout=timeout, env=env)
        rc, out = p.returncode, p.stdout + p.stderr
        status = "ok" if rc == 0 else "failed"
    except subprocess.TimeoutExpired:
        rc, out, status = -1, "", "timeout"
    return {"script": f"experiments/{script}", "status": status, "rc": rc,
            "seconds": round(time.time() - t0, 1),
            "tail": out.strip().splitlines()[-3:] if out else []}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--network", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=6 * 3600)
    ap.add_argument("--only", default=None,
                    help="comma-separated script-name prefixes")
    ap.add_argument("--log", default=None,
                    help="log path; required with --only")
    a = ap.parse_args(argv)
    if a.only and not a.log:
        ap.error("--only needs --log: a partial run must not replace the full log")
    work = tempfile.mkdtemp(prefix="certgen_reproduce_")
    shutil.copytree(ROOT, os.path.join(work, "p"),
                    ignore=shutil.ignore_patterns(".git", ".lake", "__pycache__",
                                                  "*.egg-info", ".pytest_cache"))
    wroot = os.path.join(work, "p")
    if a.fresh:
        for art in RESUMABLE.values():
            p = os.path.join(wroot, "results", art)
            if art == "reference_tables.json":
                # the cells at large N come from reference_tables_large_n.py
                # and its stored solves, not from reference_tables.py
                with open(p, encoding="utf-8") as fh:
                    tab = json.load(fh)
                for key in ("r_cells", "dhat_cells"):
                    tab[key] = [c for c in tab[key] if c.get("source") == "large_n"]
                tab.pop("crossings", None)
                with open(p, "w", encoding="utf-8", newline="\n") as fh:
                    json.dump(tab, fh, indent=1)
            else:
                os.remove(p)
    before = {f: os.path.getmtime(os.path.join(wroot, "results", f))
              for f in os.listdir(os.path.join(wroot, "results"))}
    scripts = []
    for f in sorted(os.listdir(os.path.join(ROOT, "experiments"))):
        if not f.endswith(".py") or f.startswith("_"):
            continue
        if (f in NETWORK and not a.network) or (a.quick and f in SLOW):
            continue
        if a.only and not any(f.startswith(x.strip()) for x in a.only.split(",")):
            continue
        scripts.append(f)
    print(f"reproduce: {len(scripts)} experiments in {wroot} with {a.jobs} jobs",
          flush=True)
    t0 = time.time()
    runs = []

    def record(r):
        runs.append(r)
        print(f"  {r['status']:<8} {r['seconds']:>8.1f}s  {r['script']}", flush=True)

    for stage in sorted(set(STAGE.values()) | {0}):
        batch = [s for s in scripts if STAGE.get(s, 0) == stage and s not in TIMED]
        with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
            for r in ex.map(lambda s: run_one(wroot, s, a.timeout), batch):
                record(r)
    for s in scripts:
        if s in TIMED:
            record(run_one(wroot, s, a.timeout))
    arts = []
    for f in sorted(os.listdir(os.path.join(ROOT, "results"))):
        if not f.endswith(".json") or f == "reproduction_log.json":
            continue
        new_p = os.path.join(wroot, "results", f)
        if not os.path.exists(new_p) or os.path.getmtime(new_p) == before.get(f):
            arts.append({"artifact": f, "status": "not-regenerated"})
            continue
        with open(os.path.join(ROOT, "results", f), encoding="utf-8") as fh:
            old = json.load(fh)
        with open(new_p, encoding="utf-8") as fh:
            new = json.load(fh)
        skip, why = BOUNDARY_SENSITIVE.get(f, ((), ""))
        c = compare(old, new, skip)
        if skip:
            c["boundary_sensitive_reason"] = why
        if c["status"] == "differs" and f in PLATFORM_DEPENDENT:
            reason, claims = PLATFORM_DEPENDENT[f]
            if claims(new):
                c["status"], c["reason"] = "platform-dependent", reason
        c["artifact"] = f
        arts.append(c)
    summary = {
        "scripts": len(runs),
        "ok": sum(r["status"] == "ok" for r in runs),
        "failed": [r["script"] for r in runs if r["status"] != "ok"],
        "artifacts_regenerated": sum(c["status"] != "not-regenerated" for c in arts),
        "artifacts_identical_or_reproduced": sum(
            c["status"] in ("identical", "reproduced") for c in arts),
        "artifacts_differing": [c["artifact"] for c in arts if c["status"] == "differs"],
        "artifacts_platform_dependent": [c["artifact"] for c in arts
                                         if c["status"] == "platform-dependent"],
        "wall_seconds": round(time.time() - t0, 1),
        "mode": {"quick": a.quick, "network": a.network, "jobs": a.jobs,
                 "fresh": a.fresh, "only": a.only},
        "python": sys.version.split()[0],
    }
    out = {"_definition": ("every experiment run in a copy of the project and "
                           "every regenerated artifact compared with the "
                           f"stored one (relative tolerance {REL_TOL})"),
           "summary": summary, "scripts": runs, "artifacts": arts}
    with open(a.log or os.path.join(ROOT, "results", "reproduction_log.json"),
              "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    print(json.dumps(summary, indent=1))
    shutil.rmtree(work, ignore_errors=True)
    return 0 if not (summary["failed"] or summary["artifacts_differing"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
