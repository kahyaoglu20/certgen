"""
Command-line interface.

    python -m certgen design   real.csv --n 1000 [--delta D] [--target F] [--severity]
    python -m certgen test     real.csv generated.csv [--n 1000] [--perm 99]
    python -m certgen compare  real.csv a.csv b.csv --n 1000 [--rep 30] [--delta D]
    python -m certgen evaluate real.csv generated.csv [--n 1000] [--perm 99] [--no-leakage]
    python -m certgen limit    2048 [--dhat 12.3]
    python -m certgen version

Every subcommand accepts --json for machine-readable output. CSV files are
read with numpy (header row optional, numeric columns only; non-numeric
columns are dropped with a notice -- choose and document an encoding for
mixed-type tables yourself, see the paper's mixed-type section). Rows with
missing values are dropped. Columns are standardised on real rows only.

Every number is computed by the library function of the same name; a
prescription that the library withholds is printed as "not identified".
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

import numpy as np

from . import __version__
from .baselines import Standardizer
from .comparison import paired_pilot, required_n_for_difference, t1_sampler
from .design import fit_floor_law, required_n
from .inference import (minimum_detectable_shift, minimum_establishable_margin,
                        same_law_test)
from .latent import certification_limit, vacuity_margin
from .moments import null_moments
from .report import evaluate


def _read_csv(path: str) -> np.ndarray:
    with open(path, "r", encoding="utf-8") as fh:
        first = fh.readline()
    delim = "," if first.count(",") >= first.count(";") else ";"
    try:
        [float(x) for x in first.strip().split(delim) if x.strip()]
        skip = 0
    except ValueError:
        skip = 1
    raw = np.genfromtxt(path, delimiter=delim, skip_header=skip, dtype=float)
    if raw.ndim == 1:
        raw = raw[:, None]
    keep = ~np.all(~np.isfinite(raw), axis=0)       # drop all-NaN (text) columns
    dropped = int((~keep).sum())
    X = raw[:, keep]
    X = X[np.isfinite(X).all(axis=1)]
    if dropped:
        print(f"[certgen] {path}: dropped {dropped} non-numeric column(s)",
              file=sys.stderr)
    if len(X) < 64:
        raise SystemExit(f"{path}: only {len(X)} complete numeric rows")
    return X


def _fmt(x: float, nd: int = 4) -> str:
    return "not identified" if not np.isfinite(x) else f"{x:.{nd}g}"


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def cmd_design(a) -> dict:
    X = Standardizer().fit_transform(_read_csv(a.real))
    out = {"rows": int(len(X)), "columns": int(X.shape[1]), "n": a.n,
           "alpha": a.alpha, "power": a.power}
    law = fit_floor_law(X, n_rep=a.n_rep, seed=a.seed)
    lo, hi = law.d_eff_ci()
    out.update({"C": law.C, "d_eff": law.d_eff, "d_eff_ci90": [lo, hi],
                "drift_p_value": law.drift_p_value,
                "quadratic_p_value": law.quad_p_value,
                "admissible": law.single_exponent_ok,
                "n_grid": law.n_grid, "floors": law.floors,
                "warnings": law.warnings})
    if 4 * a.n <= len(X):
        mom = null_moments(X, a.n, seed=a.seed)
        out["null_moments"] = {"phi2": mom.phi2, "phi": mom.phi, "sd_d2": mom.sd_d2,
                               "tau2": mom.tau2, "lam_max": mom.lam_max, "r": mom.r,
                               "lam_star": mom.lam_star}
        out["minimum_detectable_shift"] = minimum_detectable_shift(
            mom, alpha=a.alpha, power=a.power)
        out["minimum_establishable_margin"] = {
            m: minimum_establishable_margin(mom, alpha=a.alpha, power=a.power, mode=m)
            for m in ("free", "debiased")}
    else:
        out["null_moments"] = None
        out["note"] = f"N = {len(X)} < 4n: detectability needs N >= 4n real rows"
    pilot = paired_pilot(X, t1_sampler(X), t1_sampler(X), a.n, n_rep=a.rep,
                         alpha=a.alpha, power=a.power, seed=a.seed)
    out["t1_pilot"] = {"sd_pair": pilot.sd_pair, "mdd": pilot.mdd,
                       "sd_pair_ci90": list(pilot.sd_pair_ci90())}
    if a.delta is not None:
        out["required_n_for_delta"] = required_n_for_difference(pilot, a.delta)
    if a.target is not None:
        out["required_n_for_floor"] = required_n(law, a.target)
        out["required_n_range"] = law.required_n_range(a.target)
    if a.severity:
        sp = law.severity_panel(seeds=tuple(range(a.seeds)))
        out["severity"] = {k: sp[k] for k in ("drift_observed", "drift_50",
                                               "drift_50_ci90", "n_seeds")}
    if not a.json:
        print(law.summary())
        if out["null_moments"] is not None:
            m = out["null_moments"]
            print(f"same-law moments at n={a.n}: phi2={m['phi2']:.4g} "
                  f"sd(D^2)={m['sd_d2']:.3g} r={m['r']:.3f} lam*={m['lam_star']:.3f}")
            print(f"  minimum detectable shift (alpha={a.alpha}, power={a.power}): "
                  f"{_fmt(out['minimum_detectable_shift'])}")
            em = out["minimum_establishable_margin"]
            print(f"  smallest establishable equivalence margin: plug-in "
                  f"{_fmt(em['free'])}, debiased {_fmt(em['debiased'])}")
        else:
            print(out["note"])
        print(f"T1 paired pilot at n={a.n}: sd_pair={pilot.sd_pair:.4g}, "
              f"MDD={pilot.mdd:.4g} (D^2 scale)")
        if a.delta is not None:
            print(f"  required n to resolve {a.delta}: {_fmt(out['required_n_for_delta'])}")
        if a.target is not None:
            print(f"  required n for floor {a.target}: {_fmt(out['required_n_for_floor'])}")
    return out


def cmd_test(a) -> dict:
    res = same_law_test(_read_csv(a.real), _read_csv(a.generated), n=a.n,
                        n_perm=a.perm, seed=a.seed)
    out = {"n": res.n, "n_perm": res.n_perm, "d2": res.observed,
           "p_hi": res.p_hi, "p_lo": res.p_lo}
    if not a.json:
        print(res.summary())
    return out


def cmd_compare(a) -> dict:
    Xr = _read_csv(a.real)
    st = Standardizer().fit(Xr)
    A, B = st.transform(_read_csv(a.a)), st.transform(_read_csv(a.b))
    pilot = paired_pilot(st.transform(Xr), A, B, a.n, n_rep=a.rep,
                         alpha=a.alpha, power=a.power, seed=a.seed)
    out = {"n": a.n, "n_rep": a.rep, "mean_diff": pilot.mean_diff,
           "sd_pair": pilot.sd_pair, "mdd": pilot.mdd,
           "sd_pair_ci90": list(pilot.sd_pair_ci90())}
    if a.delta is not None:
        out["required_n_for_delta"] = required_n_for_difference(pilot, a.delta)
    if not a.json:
        print(f"paired difference D^2(X,A) - D^2(X,B) at n={a.n}: mean "
              f"{pilot.mean_diff:+.4g}, sd {pilot.sd_pair:.4g}, MDD {pilot.mdd:.4g}")
        if a.delta is not None:
            print(f"  required n to resolve {a.delta}: {_fmt(out['required_n_for_delta'])}")
    return out


def cmd_evaluate(a) -> dict:
    Xr, Xg = _read_csv(a.real), _read_csv(a.generated)
    rep = evaluate(Xr, Xg, n_per_side=a.n, n_perm=a.perm, seed=a.seed,
                   leakage=not a.no_leakage)
    if not a.json:
        print(rep.summary())
    return _jsonable(rep.to_dict())


def cmd_limit(a) -> dict:
    cl = certification_limit(a.N)
    out = {"N": a.N, "d_star_limit_nominal": cl["d_star_limit"],
           "d_star_limit_measured": cl["d_star_limit_measured"],
           "in_tabulated_range": cl["in_tabulated_range"],
           "warnings": cl["warnings"],
           "note": ("beyond this dimension a certificate through the empirical "
                    "measure is no better than the constant baseline; it limits "
                    "what can be certified, not what can be achieved")}
    if "d_star_limit_measured_ci90" in cl:
        out["d_star_limit_measured_ci90"] = cl["d_star_limit_measured_ci90"]
    if a.dhat is not None:
        out["vacuity_margin"] = vacuity_margin(a.dhat, a.N)
    if not a.json:
        print(f"certification limit at N = {a.N}: measured-units d_hat "
              f"{_fmt(out['d_star_limit_measured'])} (nominal "
              f"{_fmt(out['d_star_limit_nominal'])})")
        for w in cl["warnings"]:
            print(f"  [!] {w}")
        print("  The limit concerns what can be certified, not what can be achieved.")
    return out


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="certgen", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, real=True):
        if real:
            sp.add_argument("real", help="CSV of real rows (numeric columns)")
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--json", action="store_true", help="print JSON")

    def rates(sp):
        sp.add_argument("--alpha", type=float, default=0.05)
        sp.add_argument("--power", type=float, default=0.80)

    d = sub.add_parser("design", help="floor law, detectability and sizing")
    common(d)
    rates(d)
    d.add_argument("--n", type=int, required=True, help="planned per-side size")
    d.add_argument("--n-rep", type=int, default=20)
    d.add_argument("--rep", type=int, default=30, help="pilot replicates")
    d.add_argument("--delta", type=float, default=None,
                   help="difference in D^2 to resolve between two generators")
    d.add_argument("--target", type=float, default=None,
                   help="target ABSOLUTE floor for the bias-based rule")
    d.add_argument("--severity", action="store_true")
    d.add_argument("--seeds", type=int, default=8)
    d.set_defaults(fn=cmd_design)

    t = sub.add_parser("test", help="exact same-law permutation test")
    common(t)
    t.add_argument("generated", help="CSV of generated rows")
    t.add_argument("--n", type=int, default=None)
    t.add_argument("--perm", type=int, default=99)
    t.set_defaults(fn=cmd_test)

    c = sub.add_parser("compare", help="paired pilot of two generated samples")
    common(c)
    rates(c)
    c.add_argument("a", help="CSV of generator A")
    c.add_argument("b", help="CSV of generator B")
    c.add_argument("--n", type=int, required=True)
    c.add_argument("--rep", type=int, default=30)
    c.add_argument("--delta", type=float, default=None)
    c.set_defaults(fn=cmd_compare)

    e = sub.add_parser("evaluate", help="full report of a generated sample")
    common(e)
    e.add_argument("generated", help="CSV of generated rows")
    e.add_argument("--n", type=int, default=None)
    e.add_argument("--perm", type=int, default=99)
    e.add_argument("--no-leakage", action="store_true",
                   help="skip the copying test; use it when real.csv holds rows the "
                        "generator never saw, against which the test cannot speak "
                        "to copying")
    e.set_defaults(fn=cmd_evaluate)

    lm = sub.add_parser("limit", help="certification limit at N")
    lm.add_argument("N", type=int)
    lm.add_argument("--dhat", type=float, default=None)
    lm.add_argument("--json", action="store_true")
    lm.set_defaults(fn=cmd_limit)

    v = sub.add_parser("version")
    v.add_argument("--json", action="store_true")
    v.set_defaults(fn=lambda a: {"version": __version__} if a.json
                   else print(f"certgen {__version__}") or {"version": __version__})

    a = p.parse_args(argv)
    out = a.fn(a)
    if getattr(a, "json", False):
        print(json.dumps(_jsonable(out), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
