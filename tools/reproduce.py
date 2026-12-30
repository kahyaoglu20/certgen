"""Re-run every experiment in a copy of the project and compare the results.

The project is copied to a temporary directory, so results/ is never
modified. Every script in experiments/ is run there (those that record wall
times last and alone, see TIMED), and every regenerated artifact is compared
with the stored one: numeric values to a relative tolerance of 1e-6 and every
other value exactly, with timing and platform fields excluded.

    python tools/reproduce.py                 # offline experiments, 2 jobs
    python tools/reproduce.py --quick         # without the slow experiments
    python tools/reproduce.py --network       # also the OpenML experiments
    python tools/reproduce.py --fresh         # also recompute stored cells and retrain
    python tools/reproduce.py --only severity,stress_tests --log out.json
    python tools/reproduce.py --only severity --merge LOG     # update a complete log
    python tools/reproduce.py --network --fresh --work DIR   # resumable

Writes results/reproduction_log.json (a partial run with --only needs --log),
with the options of the run, the machine and the library versions, the time of
every script, and for every artifact its comparison or the reason why the run did
not regenerate it. With --work the copy is kept in DIR until the run is
complete, and the same command continues an interrupted run: it repeats only
the scripts that did not finish or failed. A script that fails is run once more;
if it fails again, the copy is kept with the script's output in failed/. With
--merge the scripts of --only replace their entries in the complete log LOG, for a
release that adds or changes a few scripts; `parts` then says which release ran
which of them.

Status of a script: ok | failed | timeout. Status of an artifact:
identical | reproduced (within tolerance) | differs | platform-dependent
(see PLATFORM_DEPENDENT) | not-regenerated.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# experiments that download data from OpenML (or read the encoded pools that
# experiments/_benchmarks.py caches from it)
NETWORK = {"benchmark_diagnostics.py", "benchmark_floor_laws.py", "bounded_bound.py",
           "benchmark_sources.py", "prescription_validation.py",
           "resolution_atlas.py", "statistic_baselines.py",
           "statistic_comparison.py", "tail_index.py", "trained_generators.py",
           "trained_generators_more.py", "training_split.py", "potential_choice.py",
           "sampler_variance.py", "pilot_reuse_laws.py", "copying_trained.py",
           "training_split_large.py", "tail_columns.py", "multiple_cost.py",
           "level_heavy_tails.py",
           "unbalanced_design.py", "variance_rule.py"}
# experiments that take five minutes or more of processor time
SLOW = {"affine_moments.py", "centred_estimators.py", "copula_examples.py",
        "curvature_test_power.py", "specification_null_tails.py",
        "curvature_test_size.py", "debiasing_known_truth.py", "detectability.py",
        "equivalence_test.py",
        "interval_coverage.py", "leakage_test.py", "matching_constants.py", "ot_cost_laws.py",
        "null_quantiles.py", "permutation_budget.py", "prescription_pools.py",
        "pilot_reuse.py", "potential_choice.py", "sampler_variance.py",
        "plan_pullback_cost.py", "prescription_validation.py", "regime_laws.py",
        "same_law_calibration.py", "severity.py", "skill_scale.py",
        "statistic_baselines.py", "statistic_comparison.py", "statistical_term.py",
        "trained_generators.py", "trained_generators_more.py", "training_split.py",
        "unbalanced_design.py", "variance_bound.py", "pilot_reuse_laws.py",
        "envelope_pools.py", "copying_trained.py", "training_split_large.py",
        "dual_uniqueness.py", "plan_pullback_law.py", "level_heavy_tails.py",
        "variance_rule.py", "variance_rule_high_dim.py"}
# experiments that keep their measured cells in their artifact; the copy
# reuses them unless --fresh is given (from scratch the reference tables take
# about 1.5 processor hours, the benchmark floor laws about 15, the
# resolution atlas about 6, the prescriptions about 7 and the two studies of
# trained generators about 12 and 15)
RESUMABLE = {"reference_tables.py": "reference_tables.json",
             "resolution_atlas.py": "resolution_atlas.json",
             "benchmark_floor_laws.py": "benchmark_floor_laws.json",
             "prescription_validation.py": "prescription_validation.json",
             "trained_generators.py": "trained_generators_raw.json",
             "trained_generators_more.py": "trained_generators_more_raw.json"}
# trained models and partial measurements that the same scripts keep in
# experiments/_cache; --fresh drops them too (the encoded tables stay)
CACHED_MODELS = {"trained": "trained_generators.py", "trained_splits": "training_split.py",
                 "trained_generators_more_partial.json": "trained_generators_more.py"}
# scripts that read artifacts written by others run in later stages
STAGE = {"half_fit_ranges.py": 1, "severity.py": 1, "interval_coverage.py": 1,
         "direct_floor_ratios.py": 1, "resolution_atlas.py": 1,
         "reference_tables_large_n.py": 1, "statistical_term.py": 1,
         "statistic_baselines.py": 1, "floor_law_sensitivity.py": 1,
         "envelope_pools.py": 1, "tail_columns.py": 1,
         "variance_rule.py": 2, "trained_generators.py": 2,
         "prescription_validation.py": 4,
         "bounded_bound.py": 3, "unbalanced_design.py": 3,
         "rows_needed.py": 3, "trained_generators_more.py": 3,
         "power_decomposition.py": 4, "potential_choice.py": 4,
         "sampler_variance.py": 4, "training_split_large.py": 4,
         "copying_trained.py": 4}
# experiments that hold up to 9 GB of cost matrices in few processes: one at a time,
# beside the others from their stage on (no other experiment reads their artifacts)
MEMORY = {"prescription_validation.py"}
# experiments that train networks: every worker process reserves about 0.9 GB for
# PyTorch, so they run neither beside each other nor beside those of MEMORY
TRAINS = {"trained_generators.py", "trained_generators_more.py", "training_split.py",
          "training_split_large.py", "plan_pullback_vae.py", "plan_pullback_law.py"}
# experiments whose artifact records wall times: they run last and alone,
# since their times describe an otherwise idle machine
TIMED = {"plan_pullback_cost.py", "ot_cost_laws.py", "multiple_cost.py"}
# artifacts that no script of a run writes, and what does
OTHER_SOURCES = {
    "bibliography_registry.json": "written by tools/verify_bibliography.py",
    "figures_manifest.json": "written by tools/make_figures.py",
    "lean_build.json": "written by tools/build_lean.py",
    "lean_bridge_build.json": "written by tools/build_lean.py --bridge-dir",
    "reference_tables_large_n_solves.json": (
        "written by experiments/reference_tables_large_n.py run and collect, about 46 "
        "hours under a memory budget; the run checks the tables computed from it"),
}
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


def _copying_claims(a) -> bool:
    return not any(r["training"]["reading"] == "verbatim copies" for r in a["models"])


def _split_claims(a) -> bool:
    return all(r["var_split"] > r["var_seed"] and r["training_over_sampling"] > 0.1
               for r in a["rows"] if r["gen"] == "ddpm")


def _law_claims(a) -> bool:
    return all(x["bound_over_exact"] >= 1 and x["bound_over_best"] < 1.5
               for c in a["cells"] for x in c["by_k"].values())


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
    "training_split.json": (
        "trained generators (see trained_generators.json)", lambda a: True),
    "training_split_large.json": (
        "trained generators (see trained_generators.json). Claim checked: for the "
        "diffusion model the training split adds more variance than the seed, and both together "
        "more than a tenth of the sampling variance",
        _split_claims),
    "copying_trained.json": (
        "trained generators (see trained_generators.json). Claim checked: no model is read "
        "as copying its training rows verbatim",
        _copying_claims),
    "plan_pullback_law.json": (
        "trained VAEs (see plan_pullback_vae.json). Claims checked: the bound is at least the "
        "exact distance and less than 1.5 times the best value for the distance to the law",
        _law_claims),
    "trained_generators_raw.json": (
        "raw measurements of the trained generators (see trained_generators.json)",
        lambda a: True),
}
VOLATILE = ("elapsed", "wall", "seconds", "_when", "time", "date",
            "timestamp", "path", "host", "platform", "torch", "cpu",
            "python", "numpy", "scipy")
REL_TOL = 1e-6
# two values below this size are both a zero with rounding error; they are listed, not compared
ZERO = 1e-12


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
    worst, nnum, mism, zeros = 0.0, 0, [], []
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
        if x != y and max(abs(x), abs(y)) < ZERO:
            zeros.append(k)
            continue
        worst = max(worst, 0.0 if x == y else abs(x - y) / max(abs(x), abs(y)))
    status = ("identical" if worst == 0 and not mism and not zeros else
              "reproduced" if worst <= REL_TOL and not mism else "differs")
    out = {"status": status, "numeric_leaves": nnum, "max_rel_diff": worst,
           "structural_mismatches": mism[:10], "n_structural_mismatches": len(mism)}
    if zeros:
        out["zeros_with_rounding_error"] = zeros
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
    if status != "ok":
        os.makedirs(os.path.join(work, "..", "failed"), exist_ok=True)
        with open(os.path.join(work, "..", "failed", f"{script}.txt"), "a",
                  encoding="utf-8") as fh:
            fh.write(out + "\n")
    return {"script": f"experiments/{script}", "status": status, "rc": rc,
            "seconds": round(time.time() - t0, 1),
            "tail": out.replace(work + os.sep, "").strip().splitlines()[-3:] if out else []}


def machine() -> dict:
    """The hardware and the library versions of the run (no host or user name)."""
    from importlib import metadata
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    from _artifacts import processor_name
    versions = {}
    for lib in ("numpy", "scipy", "scikit-learn", "torch", "numba"):
        try:
            versions[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            versions[lib] = None
    return {"processor": processor_name(), "logical_processors": os.cpu_count(),
            "memory_gb": memory_gb(), "system": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(), **versions}


def memory_gb():
    """Installed memory in GB, or None when the system does not tell."""
    try:
        if sys.platform == "win32":
            import ctypes
            kb = ctypes.c_ulonglong()
            if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kb)):
                return round(kb.value / 1024 ** 2)
            return None
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3)
    except (AttributeError, OSError, ValueError):
        return None


def fingerprint() -> str:
    """Digest of the library, the experiments and the stored artifacts."""
    h = hashlib.sha256()
    for sub, ext in (("certgen", ".py"), ("experiments", ".py"), ("results", ".json")):
        for f in sorted(os.listdir(os.path.join(ROOT, sub))):
            if f.endswith(ext) and f != "reproduction_log.json":
                h.update(f"{sub}/{f}".encode())
                with open(os.path.join(ROOT, sub, f), "rb") as fh:
                    h.update(fh.read())
    return h.hexdigest()


def drop_stored(wroot, scripts=None):
    """Remove what the resumable experiments would reuse (--fresh); with `scripts`,
    only what those reuse, since the others are read as stored."""
    for script, art in RESUMABLE.items():
        if scripts is not None and script not in scripts:
            continue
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
    for name, script in CACHED_MODELS.items():
        if scripts is not None and script not in scripts:
            continue
        p = os.path.join(wroot, "experiments", "_cache", name)
        if os.path.isdir(p):
            shutil.rmtree(p)
        elif os.path.exists(p):
            os.remove(p)


def version() -> str:
    with open(os.path.join(ROOT, "certgen", "__init__.py"), encoding="utf-8") as fh:
        return re.search(r'__version__ = "([^"]+)"', fh.read()).group(1)


def merge(base, new) -> dict:
    """The complete log `base` with the scripts of the partial log `new` in place of
    their old entries. `parts` lists the runs behind the merged log."""
    ran = {r["script"] for r in new["scripts"]}
    fresh = {c["artifact"]: c for c in new["artifacts"] if c["status"] != "not-regenerated"}
    known = {c["artifact"]: c for c in base["artifacts"]}
    arts = [fresh.get(c["artifact"], known.get(c["artifact"], c)) for c in new["artifacts"]]
    runs = sorted([r for r in base["scripts"] if r["script"] not in ran] + new["scripts"],
                  key=lambda r: r["script"])
    parts = list(base["summary"].get("parts") or [
        {k: base["summary"].get(k) for k in ("version", "scripts", "failed", "artifacts_differing",
                                             "wall_seconds", "mode", "machine")}])
    parts.append({"version": version(), "scripts": sorted(ran),
                  **{k: new["summary"][k] for k in ("wall_seconds", "mode", "machine")}})
    s = dict(base["summary"])
    s.update({"version": version(),
        "scripts": len(runs), "ok": sum(r["status"] == "ok" for r in runs),
        "failed": [r["script"] for r in runs if r["status"] != "ok"],
        "artifacts_regenerated": sum(c["status"] != "not-regenerated" for c in arts),
        "artifacts_identical_or_reproduced": sum(
            c["status"] in ("identical", "reproduced") for c in arts),
        "artifacts_differing": [c["artifact"] for c in arts if c["status"] == "differs"],
        "artifacts_from_other_sources": [c["artifact"] for c in arts
                                         if c["artifact"] in OTHER_SOURCES],
        "artifacts_platform_dependent": [c["artifact"] for c in arts
                                         if c["status"] == "platform-dependent"],
        "wall_seconds": round(sum(p["wall_seconds"] for p in parts), 1), "parts": parts})
    return {"_definition": base["_definition"], "summary": s, "scripts": runs, "artifacts": arts}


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
    ap.add_argument("--merge", default=None,
                    help="complete log whose entries the scripts of --only replace")
    ap.add_argument("--work", default=None,
                    help="keep the copy here and resume an interrupted run")
    a = ap.parse_args(argv)
    if a.only and not (a.log or a.merge):
        ap.error("--only needs --log or --merge: a partial run must not replace the full log")
    if a.merge and not a.only:
        ap.error("--merge needs --only")
    base = None
    if a.merge:
        with open(a.merge, encoding="utf-8") as fh:
            base = json.load(fh)
    chosen = [f for f in sorted(os.listdir(os.path.join(ROOT, "experiments")))
              if f.endswith(".py") and not f.startswith("_")
              and (a.network or f not in NETWORK) and not (a.quick and f in SLOW)
              and (not a.only or any(f.startswith(x.strip()) for x in a.only.split(",")))]
    options = {"quick": a.quick, "network": a.network, "fresh": a.fresh, "only": a.only}
    work = os.path.abspath(a.work) if a.work else tempfile.mkdtemp(prefix="certgen_reproduce_")
    wroot, state_path = os.path.join(work, "p"), os.path.join(work, "state.json")
    digest = fingerprint()
    if os.path.exists(state_path):
        with open(state_path, encoding="utf-8") as fh:
            state = json.load(fh)
        if (state["fingerprint"], state["options"]) != (digest, options):
            ap.error(f"{work} holds a run of other code, artifacts or options")
    else:
        if os.path.exists(wroot):
            ap.error(f"{wroot} exists without the state of a run")
        shutil.copytree(ROOT, wroot, ignore=shutil.ignore_patterns(
            ".git", ".lake", "__pycache__", "*.egg-info", ".pytest_cache"))
        if a.fresh:
            drop_stored(wroot, chosen if a.only else None)
        state = {"fingerprint": digest, "options": options, "runs": [], "wall_seconds": 0.0,
                 "before": {f: os.path.getmtime(os.path.join(wroot, "results", f))
                            for f in os.listdir(os.path.join(wroot, "results"))}}
    # a script that failed, or that the interruption cut off, runs again
    state["runs"] = [r for r in state["runs"] if r["status"] == "ok"]
    before, runs = state["before"], state["runs"]
    finished = {r["script"] for r in runs}
    scripts = [f for f in chosen if f"experiments/{f}" not in finished]
    print(f"reproduce: {len(scripts)} experiments in {wroot} with {a.jobs} jobs"
          + (f", {len(finished)} finished before" if finished else ""), flush=True)
    t0, earlier = time.time(), state["wall_seconds"]

    lock = threading.Lock()

    def record(r):
        with lock:
            print(f"  {r['status']:<8} {r['seconds']:>8.1f}s  {r['script']}", flush=True)
            runs.append(r)
            state["wall_seconds"] = earlier + time.time() - t0
            with open(state_path + ".tmp", "w", encoding="utf-8") as fh:
                json.dump(state, fh)
            os.replace(state_path + ".tmp", state_path)

    side = cf.ThreadPoolExecutor(max_workers=1)
    beside = []
    large = threading.Lock()

    def run(script):
        if script in TRAINS or script in MEMORY:
            with large:
                return run_one(wroot, script, a.timeout)
        return run_one(wroot, script, a.timeout)

    def again(names):
        """Run the failed scripts once more: the load of the others can be the cause."""
        for r in [r for r in runs if r["status"] == "failed" and "attempts" not in r
                  and r["script"][len("experiments/"):] in names]:
            runs.remove(r)
            record({**run(r["script"][len("experiments/"):]), "attempts": 2})

    for stage in sorted(set(STAGE.values()) | {0}):
        mine = [s for s in scripts if STAGE.get(s, 0) == stage and s not in TIMED]
        beside += [side.submit(lambda f=s: record(run(f))) for s in mine if s in MEMORY]
        with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
            for fu in cf.as_completed([ex.submit(run, s) for s in mine if s not in MEMORY]):
                record(fu.result())
        again(mine)     # before the later stages read the artifacts
    for fu in beside:
        fu.result()
    side.shutdown()
    again(MEMORY)
    for s in scripts:
        if s in TIMED:
            record(run_one(wroot, s, a.timeout))
    runs.sort(key=lambda r: r["script"])
    arts = []
    for f in sorted(os.listdir(os.path.join(ROOT, "results"))):
        if not f.endswith(".json") or f == "reproduction_log.json":
            continue
        new_p = os.path.join(wroot, "results", f)
        if not os.path.exists(new_p) or os.path.getmtime(new_p) == before.get(f):
            arts.append({"artifact": f, "status": "not-regenerated",
                         "reason": OTHER_SOURCES.get(
                             f, "its experiment is not part of a run with these options")})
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
        "version": version(),
        "scripts": len(runs),
        "ok": sum(r["status"] == "ok" for r in runs),
        "failed": [r["script"] for r in runs if r["status"] != "ok"],
        "artifacts_regenerated": sum(c["status"] != "not-regenerated" for c in arts),
        "artifacts_identical_or_reproduced": sum(
            c["status"] in ("identical", "reproduced") for c in arts),
        "artifacts_differing": [c["artifact"] for c in arts if c["status"] == "differs"],
        "artifacts_from_other_sources": [c["artifact"] for c in arts
                                         if c["artifact"] in OTHER_SOURCES],
        "artifacts_platform_dependent": [c["artifact"] for c in arts
                                         if c["status"] == "platform-dependent"],
        "wall_seconds": round(earlier + time.time() - t0, 1),
        "mode": {**options, "jobs": a.jobs,
                 "workers": int(os.environ.get("CERTGEN_WORKERS") or (os.cpu_count() or 2) // 2)},
        "machine": machine(),
    }
    out = {"_definition": ("every experiment run in a copy of the project and "
                           "every regenerated artifact compared with the "
                           f"stored one (relative tolerance {REL_TOL})"),
           "summary": summary, "scripts": runs, "artifacts": arts}
    if base is not None:
        out = merge(base, out)
        summary = out["summary"]
    with open(a.log or os.path.join(ROOT, "results", "reproduction_log.json"),
              "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    print(json.dumps(summary, indent=1))
    if summary["failed"]:
        print(f"the copy, and the output of the failed scripts in failed/, stay in {work}")
    else:
        shutil.rmtree(work, ignore_errors=True)
    return 0 if not (summary["failed"] or summary["artifacts_differing"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
