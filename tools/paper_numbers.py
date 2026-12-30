"""Every measured number of the manuscript, computed from results/.

Each function covers one part of paper/main.tex and returns the numbers it
quotes, formatted exactly as they are printed; tables are returned as the
LaTeX of their bodies. tests/test_manuscript.py requires every value to
appear in the manuscript, and every numeric literal of the manuscript body to
be one of these values, a design parameter listed in DESIGN_PARAMETERS, or a
figure quoted from a cited work (CITED_FIGURES).

    python tools/paper_numbers.py            # print every number
"""
from __future__ import annotations

import json
import os
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def load(name):
    with open(os.path.join(ROOT, "results", name), encoding="utf-8") as fh:
        return json.load(fh)


WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven",
         "eight", "nine", "ten", "eleven", "twelve")


def word(k: int) -> str:
    """A count as an English word (up to twelve), otherwise as digits."""
    return WORDS[k] if 0 <= k < len(WORDS) else str(k)


def rnd(x, nd: int) -> str:
    """x rounded half-up on its decimal representation to twelve significant
    digits, so that 0.8575, also when computed as 0.8574999999999999,
    prints as 0.858."""
    q = Decimal(f"{float(x):.12g}").quantize(Decimal(1).scaleb(-nd),
                                             rounding=ROUND_HALF_UP)
    s = f"{q:.{nd}f}"
    return "0." + "0" * nd if s.startswith("-0.") and float(s) == 0 and nd else s


def f1(x):
    return rnd(x, 1)


def f2(x):
    return rnd(x, 2)


def f3(x):
    return rnd(x, 3)


def signed(x, nd=3):
    """A value with an explicit sign; the minus as a math minus."""
    v = rnd(x, nd)
    return ("$-$" + v[1:]) if v.startswith("-") else v


def pct0(x):
    return rnd(100 * x, 0) + "\\%"


def pct1(x):
    return rnd(100 * x, 1) + "\\%"


def spct1(x):
    """A signed percentage with one decimal; the minus as a math minus."""
    v = rnd(100 * x, 1)
    return (("$-$" + v[1:]) if v.startswith("-") else v) + "\\%"


def span(vals, fmt):
    """'lo--hi' of formatted values, or one value when both print alike."""
    a, b = fmt(min(vals)), fmt(max(vals))
    return a if a == b else f"{a}--{b}"


def pct_span(vals):
    """A range of percentages printed once with the unit: 60--74\\%."""
    return span([100 * v for v in vals], lambda x: rnd(x, 0)) + "\\%"


def pct1_span(vals):
    """A range of percentages with one decimal: 4.7--30.5\\%."""
    return span([100 * v for v in vals], lambda x: rnd(x, 1)) + "\\%"


def thousands(n):
    """LaTeX thin-space thousands separator: 16384 -> 16\\,384."""
    return f"{int(n):,}".replace(",", "\\,")


def sci(x, nd=1):
    """x in scientific notation for the running text: 4.8 \\times 10^{-15}."""
    m, e = f"{float(x):.{nd}e}".split("e")
    return f"${m} \\times 10^{{{int(e)}}}$"


def tabular(spec, header, rows, top=True):
    """The body of a booktabs table."""
    L = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", " & ".join(header) + " \\\\",
         "\\midrule"]
    L += [" & ".join(r) + " \\\\" for r in rows]
    L += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(L)


# --------------------------------------------------------------------------
# Section 3: the plug-in distance and its floor

def floor_section():
    a = load("affine_moments.json")
    cells = a["cells"]
    at100 = [c for c in cells if c["n"] == min(x["n"] for x in cells)]
    gains = [c["relative_gain_at_lam_star"] for c in at100]
    return {
        "aff_d": str(a["d"]),
        "aff_pairs": str(a["pairs"]),
        "aff_identity_err": sci(max(r["max_rel_error"] for r in a["identity"])),
        "aff_max_z": f1(max(a["max_abs_z_bias"], a["max_abs_z_var"])),
        "aff_lamstar_err": f3(max(abs(c["lam_star_measured"] - c["lam_star_pred"])
                                  for c in cells)),
        "aff_gain_lo": pct1(min(gains)),
        "aff_gain_hi": pct1(max(gains)),
        "aff_n_list": ", ".join(thousands(n) for n in sorted({c["n"] for c in cells})),
        "aff_lams": ", ".join(rnd(l, 1).rstrip("0").rstrip(".") if l != 1 else "1"
                              for l in sorted({r["lam"] for c in cells for r in c["rows"]})),
    }


KT_NAMES = {"independent": "independent columns", "reverse": "reversed",
            "dilation": "dilation (family)", "low rank": "low rank"}


def knowntruth_section():
    """The corrected distance off the family, where W2^2 is exact (Section 3.5, B.2)."""
    r = load("debiasing_known_truth.json")
    C = {c["case"]: c for c in r["cases"]}
    lo_n, hi_n = min(r["n_grid"]), max(r["n_grid"])
    pair = [x for k in ("independent", "reverse") for x in C[k]["rows"]]
    low, dil = C["low rank"]["rows"], C["dilation"]["rows"]

    def at(rows, n):
        return next(x for x in rows if x["n"] == n)

    def drift(rows):
        a, b = at(rows, hi_n // 4), at(rows, hi_n)
        d = b["theta_minus_w2"] - a["theta_minus_w2"]
        return d, d / np.hypot(a["theta_minus_w2_se"], b["theta_minus_w2_se"])

    body = []
    for k in ("dilation", "independent", "reverse", "low rank"):
        c = C[k]
        a, b = at(c["rows"], lo_n), at(c["rows"], hi_n)
        w2 = c["w2sq"]
        body.append([KT_NAMES[k], f2(c["scale_ratio"]),
                     f2(a["relative_floor"]), f2(b["relative_floor"]),
                     f2(a["bias_over_correction"]), f2(b["bias_over_correction"]),
                     spct1(a["theta_minus_w2"] / w2), spct1(b["theta_minus_w2"] / w2),
                     spct1(a["arith_minus_w2"] / w2), spct1(b["arith_minus_w2"] / w2),
                     f2(c["slope_d2_on_correction"])])
    head = (" & & \\multicolumn{2}{c}{relative floor} & \\multicolumn{2}{c}{$b_n/g_n$}"
            " & \\multicolumn{2}{c}{geometric} & \\multicolumn{2}{c}{arithmetic} & \\\\\n"
            "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\n"
            f"case & scale ratio & {lo_n} & {thousands(hi_n)} & {lo_n} & {thousands(hi_n)}"
            f" & {lo_n} & {thousands(hi_n)} & {lo_n} & {thousands(hi_n)} & slope")
    table = "\n".join(["\\begin{tabular}{lrrrrrrrrrr}", "\\toprule", head + " \\\\",
                       "\\midrule"] + [" & ".join(row) + " \\\\" for row in body]
                      + ["\\bottomrule", "\\end{tabular}"])
    d_low, z_low = drift(low)
    d_ind, z_ind = drift(C["independent"]["rows"])
    d_dil, z_dil = drift(dil)
    return {
        "kt_reps": str(r["replicates"]),
        "kt_n_hi": thousands(hi_n),
        "kt_n_quarter": thousands(hi_n // 4),
        "kt_lam": f2(r["lam_dilation"]),
        "kt_w2": f2(C["independent"]["w2sq"]),
        "kt_dil_maxz": f1(max(abs(x["theta_minus_w2"]) / x["theta_minus_w2_se"] for x in dil)),
        "kt_ind_err": pct1_span([abs(x["theta_minus_w2"]) / C["independent"]["w2sq"]
                                 for x in pair]),
        "kt_ind_arith": pct1_span([abs(x["arith_minus_w2"]) / C["independent"]["w2sq"]
                                   for x in pair]),
        "kt_ind_bg": span([x["bias_over_correction"] for x in pair], f2),
        "kt_ind_bmin": span([x["bias_over_min_floor"] for x in pair], f1),
        "kt_ind_r": span([x["min_over_max_floor"] for x in pair], f2),
        "kt_low_err_hi": pct1(abs(at(low, lo_n)["theta_minus_w2"]) / C["low rank"]["w2sq"]),
        "kt_low_err_lo": pct1(abs(at(low, hi_n)["theta_minus_w2"]) / C["low rank"]["w2sq"]),
        "kt_low_share": pct_span([1 - x["bias_over_correction"] for x in low]),
        "kt_low_bmin": span([x["bias_over_min_floor"] for x in low], f2),
        "kt_low_raw": pct1_span([x["bias"] / C["low rank"]["w2sq"] for x in low]),
        "kt_low_relf_lo": f1(at(low, lo_n)["relative_floor"]),
        "kt_low_relf_hi": f1(at(low, hi_n)["relative_floor"]),
        "kt_low_slope": f2(C["low rank"]["slope_d2_on_correction"]),
        "kt_low_drift": f2(d_low), "kt_low_drift_z": f1(z_low),
        "kt_ind_drift": f2(d_ind), "kt_ind_drift_z": f1(z_ind),
        "kt_dil_drift_z": f1(abs(z_dil)),
        "table_knowntruth": table,
    }


def centred_section():
    """The centred and hedged estimators of Papp and Sherlock against the
    geometric correction, where W2^2 is exact (Section 3.5, Appendix B.2)."""
    r = load("centred_estimators.json")
    C = {c["case"]: c for c in r["cases"]}
    full = [x for k in ("independent", "reverse", "dilation") for x in C[k]["rows"]]
    low = C["low rank"]["rows"]

    def err(rows, est):
        return [x["estimators"][est]["error_pct"] / 100 for x in rows]

    def share(rows, est):
        return [x["estimators"][est]["share_bound_holds"] for x in rows]

    sd_ratio = [x["estimators"]["V"]["sd_pct"] / x["estimators"]["geometric"]["sd_pct"]
                for c in C.values() for x in c["rows"]]
    fam = [abs(x["family_check"][f"{u}_bias"] - x["family_check"][f"{u}_predicted"])
           / x["family_check"][f"{u}_bias_se"]
           for x in C["dilation"]["rows"] for u in ("U_P", "U_Q")]
    assert min(err(full, "V")) > 0 and max(err(full, "hedged L")) < 0
    assert max(err(low, "V")) < 0
    return {
        "cs_reps": str(r["replicates"]),
        "cs_geo_err": pct1(max(abs(v) for v in err(full, "geometric"))),
        "cs_geo_err_big": pct1(max(abs(v) for x, v in zip(full, err(full, "geometric"))
                                   if x["n"] >= 1000)),
        "cs_V_err": pct1_span(err(full, "V")),
        "cs_V_cover": pct_span(share(full, "V")),
        "cs_L_err": pct1_span([-v for v in err(full, "hedged L")]),
        "cs_lr_V_err": pct1_span([-v for v in err(low, "V")]),
        "cs_lr_V_cover": pct_span(share(low, "V")),
        "cs_lr_plug": pct1_span(err(low, "plug-in")),
        "cs_sd_ratio": span(sd_ratio, f2),
        "cs_fam_z": f1(max(fam)),
    }


# --------------------------------------------------------------------------
# Section 4: tests

CALIB_LAWS = {"gaussian_d8": "Gaussian, $d = 8$",
              "corr_gaussian_d8": "correlated Gaussian, $d = 8$",
              "t3_d6": "Student-$t_3$ marginals, $d = 6$",
              "lognormal_d6": "lognormal marginals, $d = 6$",
              "copula_d6": "Gaussian copula, $d = 6$",
              "mixed_d6": "binary and Gaussian, $d = 6$"}


def calibration_section():
    """Same-law tests against the ratio N/n (Sections 3.6 and 4.1, B.3)."""
    c = load("same_law_calibration.json")
    cells = c["cells"]
    n = c["n_per_side"]
    ratio = lambda x: round(x["N"] / n)          # noqa: E731
    at = lambda r: [x for x in cells if ratio(x) == r]   # noqa: E731
    rows, last = [], None
    for x in sorted(cells, key=lambda x: (list(CALIB_LAWS).index(x["law"]), x["N"])):
        name = CALIB_LAWS[x["law"]] if x["law"] != last else ""
        last = x["law"]
        rows.append([name, str(ratio(x)), f3(x["replicate_hi_05"]), f3(x["replicate_lo_05"]),
                     f3(x["permutation_hi_05"]), f3(x["permutation_lo_05"]), f2(x["kappa"])])
    body = tabular("lrccccc", ["law", "$N/n$", "upper", "lower", "upper", "lower",
                               "$\\kappa$"], rows).split("\n")
    # a two-level header: the tests over their two tails
    body[1:2] = ["\\toprule",
                 " & & \\multicolumn{2}{c}{re-split} & \\multicolumn{2}{c}{permutation} & \\\\",
                 "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}"]
    table = "\n".join(body)
    perm = [x[k] for x in cells for k in ("permutation_hi_05", "permutation_lo_05")]
    return {
        "calib_n": str(n),
        "calib_n_laws": word(len({x["law"] for x in cells})),
        "calib_trials": thousands(c["trials_per_cell"]),
        "calib_B": str(c["n_rep"]),
        "calib_ratios": ", ".join(str(r) for r in sorted({ratio(x) for x in cells})),
        "calib_rep_size_half": pct1_span([x["replicate_hi_05"] for x in at(2)]),
        "calib_rep_max": pct1(max(x["replicate_hi_05"] for x in cells)),
        "calib_rep_size_eighth": pct1_span([x["replicate_hi_05"] for x in at(8)]),
        "calib_perm_size": pct1_span(perm),
        "calib_mc_se": pct1(c["mc_se_at_005"]),
        "kappa_half": span([x["kappa"] for x in at(2)], f2),
        "kappa_eighth": span([x["kappa"] for x in at(8)], f2),
        "table_calibration": table,
    }


def _atoms(law):
    """Number of support points of a purely discrete law named 'k m-level' or
    'k binary', else None."""
    import re as _re
    m = _re.fullmatch(r"(\d+) (binary|(\w+)-level)", law)
    if not m:
        return None
    levels = 2 if m.group(2) == "binary" else WORDS.index(m.group(3))
    return levels ** int(m.group(1))


def leakage_section():
    """Operating characteristics of the copying test (Section 4.4, B.5)."""
    t = load("leakage_test.json")
    rows = t["rows"]

    def get(kind, law, value):
        hit = [r for r in rows if r["kind"] == kind and r["law"] == law
               and np.isclose(r["value"], value)]
        assert len(hit) == 1, (kind, law, value)
        return hit[0]
    size = [r for r in rows if r["kind"] == "size"]
    laws2 = ("copula_d6", "corr_gaussian_d8")
    mild, strong = 0.9, min(r["value"] for r in rows if r["kind"] == "concentration")
    over = max(r["value"] for r in rows if r["kind"] == "overdensity")
    clean = [r for r in rows if r["kind"] in ("size", "concentration", "overdensity", "peaked")]
    copies = [r for r in rows if r["kind"] == "copying"]
    assert all(r["readings"]["verbatim copies"] == 0 for r in clean)          # the text says so
    assert min(r["value"] for r in copies if r["readings"]["verbatim copies"] == 1) == 0.05
    assert all(r["readings"]["verbatim copies"] == 1 for r in copies if r["value"] >= 0.05)
    assert sum(r["kind"] == "peaked" for r in rows) == 4
    return {
        "leak_copy5_rate": pct0(get("copying", "copula_d6", 0.05)["rate_global"]),
        "leak_clean_trials": thousands(sum(r["trials"] for r in clean)),
        "leak_pert_undecided": pct_span([get("perturbation", "copula_d6", v)["readings"]["undecided"]
                                         for v in (0.1, 0.25)]) + " of trials",
        "leak_n_laws": word(len(size)),
        "leak_n_real": thousands(t["n_real"]),
        "leak_n_gen": str(t["n_gen"]),
        "leak_trials": str(t["trials"]),
        "leak_cells": str(t["cells"]),
        "leak_size_max": pct1(max(r["rate_global"] for r in size)),
        "leak_mc_se": pct1(t["mc_se_at_005"]),
        "leak_copy_frac": pct0(0.1),
        "leak_copy_power": pct0(get("copying", "copula_d6", 0.1)["rate_global"]),
        "leak_copy_frac_all": pct0(min(r["value"] for r in rows if r["kind"] == "copying"
                                       and r["rate_global"] == 1.0)),
        "leak_copy_ndr": f1(get("copying", "copula_d6", 0.1)["near_dup_median"]),
        "leak_copy5_frac": pct0(0.05),
        "leak_copy5_ndr": f1(get("copying", "copula_d6", 0.05)["near_dup_median"]),
        "leak_perturb_q_rate": pct0(get("perturbation", "copula_d6", 0.25)["rate_global"]),
        "leak_perturb_h_rate": pct1(get("perturbation", "copula_d6", 0.5)["rate_global"]),
        "leak_contract_lam": rnd(mild, 1),
        "leak_contract_rate": pct_span([get("concentration", l, mild)["rate_global"]
                                        for l in laws2]),
        "leak_strong_lam": rnd(strong, 1),
        "leak_conc_ndr_cop": f1(get("concentration", "copula_d6", strong)["near_dup_median"]),
        "leak_conc_ndr_corr": f1(get("concentration", "corr_gaussian_d8", strong)
                                 ["near_dup_median"]),
        "leak_over_rate": pct_span([get("overdensity", l, over)["rate_global"] for l in laws2]),
        "leak_support_max": thousands(max(
            int(lv) ** int(c) for c, lv in (r["law"][3:].split("_num")[0].split("x")
                                            for r in size if r["law"].startswith("cat")))),
    }


def regime_section():
    """Exponents of discrete, mixed, clustered and regular laws (3.7, B.8)."""
    r = load("regime_laws.json")
    rows_in = r["rows"]
    rows = []
    for x in rows_in:
        lo, hi = x["d_eff_ci90"]
        a = _atoms(x["law"])
        import re as _re
        name = _re.sub(r" d=(\d+)$", r", $d = \1$", x["law"])
        rows.append([name, "---" if a is None else f"${a}$" if a < 10 ** 4
                     else f"$10^{{{len(str(a)) - 1}}}$",
                     f2(x["d_eff"]), f"[{f2(lo)}, {f2(hi)}]", f3(x["quad_p"]),
                     "yes" if x["admissible"] else "no"])
    table = tabular("lcccc" + "c", ["law", "atoms", "$\\deff$", "$90\\%$ interval",
                                    "$p$ quad.", "admissible"], rows)
    ci4 = [x for x in rows_in if x["ci_contains_4"]]
    assert all(_atoms(x["law"]) for x in ci4)                # the text says so
    atoms = sorted(a for a in (_atoms(x["law"]) for x in rows_in) if a)
    g4 = [x for x in rows_in if x["law"] == "Gaussian d=4"]
    assert len(g4) == 1 and not g4[0]["ci_contains_4"]
    return {
        "regime_n_laws": str(len(rows_in)),
        "regime_N": thousands(r["N"]),
        "regime_n_adm": str(sum(x["admissible"] for x in rows_in)),
        "regime_atoms_lo": str(atoms[0]),
        "regime_atoms_hi": f"10^{{{len(str(atoms[-1])) - 1}}}",
        "regime_ci4_atoms": " and ".join(str(_atoms(x["law"])) for x in
                                         sorted(ci4, key=lambda x: _atoms(x["law"]))),
        "regime_g4": f2(g4[0]["d_eff"]),
        "table_regimes": table,
    }


def statterm_section():
    """The statistical term against its bracket (Appendix D.2, D.6)."""
    s = load("statistical_term.json")
    rows = s["rows"]
    frac = [1.0 / r["ratio_r_over_S"] for r in rows]       # dual lower bound / upper end
    assert all(f <= 1.0 + 1e-9 for f in frac)
    dims = sorted({r["d"] for r in rows})
    ns = sorted({r["N"] for r in rows})
    return {
        "st_n_laws": word(len(dims)),
        "st_d_lo": str(dims[0]),
        "st_d_hi": str(dims[-1]),
        "st_n_min": str(ns[0]),
        "st_n_max": thousands(ns[-1]),
        "st_frac_lo": pct0(min(frac)),
        "st_frac_hi": pct0(max(frac)),
        "st_steps": thousands(s["steps"]),
        "st_eval": str(s["eval_batches"]),
        "st_reps": word(s["reps"]),
    }


def tables_section():
    """Transfer of the isotropic reference tables to other laws (Appendix D.5)."""
    sm = load("transfer_smooth_laws.json")["band_residual_summary"]
    fam = load("transfer_probe.json")["families"]
    lat = fam["lattice"]["band_range"] + fam["mixed_type"]["band_range"]
    assert not fam["heavy_tailed"]["transfers"]          # the text says so
    return {
        "tab_smooth_n": str(sm["n_cells"]),
        "tab_smooth_lo": spct1(sm["min_residual"]),
        "tab_smooth_hi": spct1(sm["max_residual"]),
        "tab_lattice_lo": spct1(min(lat)),
        "tab_lattice_hi": spct1(max(lat)),
        "tab_heavy_hi": spct1(fam["heavy_tailed"]["band_range"][1]),
    }


def ot_section():
    """Cost of one exact two-sample distance (Sections 3.8 and 11)."""
    o = load("ot_cost.json")
    top = max(c["n"] for c in o["cells"])
    big = [c for c in o["cells"] if c["n"] == top]
    return {
        "ot_n": thousands(top),
        "ot_sec": span([c["seconds_median"] for c in big], lambda x: rnd(x, 0)),
        "ot_gb": f2(big[0]["cost_matrix_GB"]),
        "ot_exp": span(list(o["time_exponent_in_n_(n>=1024)"].values()), f1),
        **ot_laws_section(),
    }


def ot_laws_section():
    """Cost of one exact distance between samples of two different laws,
    against samples of one law (Sections 3.8 and 11)."""
    o = load("ot_cost_laws.json")
    cells = sorted(o["cells"], key=lambda c: c["n"])
    top, first = cells[-1], cells[0]
    ratio = top["time_ratio_to_same_law"]
    sec = top["seconds_median"]
    # different laws are slower at every size, and more so at larger sizes
    for k in ("independent", "low rank"):
        r = [c["time_ratio_to_same_law"][k] for c in cells]
        assert min(r) > 1 and all(a < b for a, b in zip(r, r[1:]))
    return {
        "otl_n": thousands(top["n"]),
        "otl_n_lo": thousands(first["n"]),
        "otl_d": str(o["d"]),
        "otl_ratio_ind": rnd(ratio["independent"], 0),
        "otl_ratio_low": rnd(ratio["low rank"], 0),
        "otl_ratio_low_lo": rnd(first["time_ratio_to_same_law"]["low rank"], 0),
        "otl_sec_same": rnd(sec["same law"], 1),
        "otl_sec_low": rnd(sec["low rank"], 0),
    }


def matching_section():
    """The bipartite matching constant on the unit square (Section 3.8)."""
    m = load("matching_constants.json")
    return {"matching_slope": f3(m["square_slope_in_log_n"]),
            "matching_slope_se": f3(m["square_slope_se"])}


STAT_NAMES = (("w2sq", "$\\Dsq$"), ("energy_u", "energy"), ("mmd2_u", "MMD$^2$"),
              ("sliced_w2", "sliced $\\Wtwo$"), ("sinkhorn", "Sinkhorn"),
              ("c2st", "classifier"), ("mmdagg", "MMDAgg"))
OT_STATS, OTHER_STATS = ("w2sq", "sinkhorn"), ("energy_u", "mmd2_u", "sliced_w2")
BASELINES = ("c2st", "mmdagg")


def _statistic_rows():
    """The rows of statistic_comparison.json with the power of the classifier
    test and of MMDAgg on the same draws (statistic_baselines.json) merged in."""
    c = load("statistic_comparison.json")
    b = {(r["kind"], r["name"], r["value"]): r for r in load("statistic_baselines.json")["rows"]}
    rows = []
    for r in c["rows"]:
        x = b[(r["kind"], r["name"], r["value"])]
        assert x["trials"] == c["trials"] and x["w2sq_power_stored"] == r["power"]["w2sq"]
        rows.append({**r, "power": {**r["power"], **x["power"]},
                     "c2st_accuracy": x["c2st_mean_accuracy"]})
    return c, rows


def statistics_section():
    """Power of the permutation test by statistic (Section 4.5)."""
    c, rows_in = _statistic_rows()
    family = {"null": "null", "translation": "translation", "contraction": "contraction",
              "shrinkage": "dependence"}
    rows = []
    for r in rows_in:
        if r["kind"] == "synthetic":
            label = family[r["name"]]
            eff = "---" if r["name"] == "null" else f1(r["value"])
        else:
            tag, gen = r["name"].split("|")
            label = f"\\texttt{{{tag}}}, {gen}"
            eff = f"$n = {int(r['value'])}$"
        rows.append([label, eff] + [f2(r["power"][s]) for s, _ in STAT_NAMES])
    table = tabular("lr" + "c" * len(STAT_NAMES), ["alternative", "effect"]
                    + [h for _, h in STAT_NAMES], rows)

    def get(kind, name, value):
        hit = [r for r in rows_in if r["kind"] == kind and r["name"] == name
               and np.isclose(r["value"], value)]
        assert len(hit) == 1, (kind, name, value)
        return hit[0]["power"]
    null = get("synthetic", "null", 0.0)
    five = [s for s, _ in STAT_NAMES if s not in BASELINES]
    tr, shr = get("synthetic", "translation", 1.0), get("synthetic", "shrinkage", 1.0)
    t2n = min(int(r["value"]) for r in rows_in if r["kind"] == "table")
    t2 = [r["power"] for r in rows_in if r["kind"] == "table"
          and r["name"].endswith("|T2") and int(r["value"]) == t2n]
    return {
        "stat_B": str(c["n_perm"]),
        "stat_d": str(c["d"]),
        "stat_n": str(c["n_synthetic"]),
        "stat_trials": str(c["trials"]),
        "stat_null_lo": pct1(min(null[s] for s in five)),
        "stat_null_hi": pct1(max(null[s] for s in five)),
        "stat_mc_se": pct1(np.sqrt(0.05 * 0.95 / c["trials"])),
        "stat_tr_w2": f2(tr["w2sq"]),
        "stat_tr_other": span([tr[s] for s in ("energy_u", "mmd2_u", "sliced_w2", "sinkhorn")], f2),
        "stat_shr_ot": span([shr[s] for s in OT_STATS], f2),
        "stat_shr_other": span([shr[s] for s in OTHER_STATS], f2),
        "stat_t2_n": str(t2n),
        "stat_t2_ot": span([p[s] for p in t2 for s in OT_STATS], f2),
        "stat_t2_other": span([p[s] for p in t2 for s in OTHER_STATS], f2),
        "table_statistics": table,
        **baseline_results(rows_in, get, c["trials"]),
    }


def baseline_results(rows_in, get, trials):
    """The numbers the text quotes for the classifier test and MMDAgg (Section
    4.5); the assertions are the claims of the text."""
    null = get("synthetic", "null", 0.0)
    tr, shr = get("synthetic", "translation", 1.0), get("synthetic", "shrinkage", 1.0)
    con = get("synthetic", "contraction", 0.5)
    tables = [r["power"] for r in rows_in if r["kind"] == "table"]
    t2 = [r["power"] for r in rows_in if r["kind"] == "table" and r["name"].endswith("|T2")]
    alt = [r["power"] for r in rows_in if not (r["kind"] == "synthetic" and r["name"] == "null")]
    # MMDAgg was at least as powerful as D^2 on every alternative, within two
    # Monte Carlo standard errors of a difference of two rates
    assert all(p["mmdagg"] >= p["w2sq"] - 2 * np.sqrt(2 * 0.25 / trials) for p in alt)
    assert shr["mmdagg"] >= shr["w2sq"] and con["mmdagg"] > 2 * con["w2sq"]
    # the classifier test was the weakest of the seven against translation,
    # below D^2 against dependence, and detected every table alternative
    assert all(p["c2st"] == min(p.values()) for p in
               [r["power"] for r in rows_in if r["kind"] == "synthetic" and r["name"] == "translation"])
    assert shr["c2st"] < shr["w2sq"] and min(p["c2st"] for p in tables) >= 0.95
    return {
        "base_null_c2st": pct1(null["c2st"]),
        "base_null_mmdagg": pct1(null["mmdagg"]),
        "base_shr_w2": f2(shr["w2sq"]),
        "base_shr_mmdagg": f2(shr["mmdagg"]),
        "base_shr_c2st": f2(shr["c2st"]),
        "base_tr_mmdagg": f2(tr["mmdagg"]),
        "base_tr_c2st": f2(tr["c2st"]),
        "base_con_w2": f2(con["w2sq"]),
        "base_con_mmdagg": f2(con["mmdagg"]),
        "base_t2_mmdagg": span([p["mmdagg"] for p in t2], f2),
        "base_tables_c2st": span([p["c2st"] for p in tables], f2),
    }


def highdim_section():
    """The variance rule in high dimension (Section 5.2, App. B.7)."""
    r = load("variance_rule_high_dim.json")
    gauss = [x for x in r["rows"] if x["setting"] == "gaussian"]
    dig = [x for x in r["rows"] if x["setting"] == "digits"][0]
    k = max(len(x["n"]) for x in r["rows"])
    body = []
    for x in gauss + [dig]:
        name = "Gaussian" if x["setting"] == "gaussian" else "\\texttt{digits}"
        ratios = [f2(v) for v in x["observed_over_extrapolated"]]
        ratios += ["---"] * (k - len(ratios))
        body.append([name, str(x["d"]), f"{thousands(x['n'][0])}--{thousands(x['n'][-1])}",
                     signed(x["slope_log_sd"], 2)] + ratios)
    head = (" & & & & \\multicolumn{" + str(k) + "}{c}{observed / extrapolated spread} \\\\\n"
            "\\cmidrule(lr){5-" + str(4 + k) + "}\n"
            "law & $d$ & $n$ & slope & "
            + " & ".join(["$n_0$"] + [f"${2 ** i}n_0$" for i in range(1, k)]))
    table = "\n".join(["\\begin{tabular}{lrrr" + "c" * k + "}", "\\toprule", head + " \\\\",
                       "\\midrule"] + [" & ".join(b) + " \\\\" for b in body]
                      + ["\\bottomrule", "\\end{tabular}"])
    fpc = 1 - np.sqrt(1 - max(dig["n"]) / dig["rows_total"])
    return {
        "hd_reps": str(r["replicates"]),
        "hd_digits_rows": thousands(dig["rows_total"]),
        "hd_digits_d": str(dig["d"]),
        "hd_digits_fpc": pct0(fpc),
        "table_highdim": table,
        **highdim_results(r, gauss, dig),
    }


def highdim_results(r, gauss, dig):
    """The numbers the text quotes from the high-dimensional check."""
    slopes = [x["slope_log_sd"] for x in gauss]
    later = [v for x in gauss for v in x["observed_over_extrapolated"][1:]]
    top = max(gauss, key=lambda x: x["d"])
    low_last = [x["observed_over_extrapolated"][-1] for x in gauss if x["d"] < top["d"]]
    assert max(later) < 1.2 and min(later) > 0.75        # the claim of the text
    return {
        "hd_dims": _list_words([str(x["d"]) for x in gauss]),
        "hd_d_top": str(top["d"]),
        "hd_n_lo": thousands(gauss[0]["n"][0]),
        "hd_n_hi": thousands(gauss[0]["n"][-1]),
        "hd_slope_lo": signed(min(slopes), 2),
        "hd_slope_hi": signed(max(slopes), 2),
        "hd_ratio": span(later, f2),
        "hd_ratio_top": span(top["observed_over_extrapolated"][1:], f2),
        "hd_ratio_low_last": span(low_last, f2),
        "hd_ratio_se": pct0(1 / np.sqrt(r["replicates"] - 1)),
        "hd_digits_slope": signed(dig["slope_log_sd"], 2),
        "hd_digits_ratio": span(dig["observed_over_extrapolated"][1:], f2),
        "hd_digits_n": f"{thousands(dig['n'][0])} to {thousands(dig['n'][-1])}",
    }


def ppc_vae_section():
    """Tightness of the plan-pullback bounds on trained VAEs (Appendix D.3)."""
    s = load("plan_pullback_vae.json")["summary"]
    assert s["all_ppc_valid"] and s["all_direct_valid"]      # bounds, as the text says
    return {
        "ppc_vae_lo": f2(s["ppc_over_exact"]["min"]),
        "ppc_vae_hi": f2(s["ppc_over_exact"]["max"]),
        "ppc_direct_lo": f2(s["direct_over_exact"]["min"]),
        "ppc_direct_hi": f2(s["direct_over_exact"]["max"]),
        "ppc_lip_lo": rnd(s["lipschitz_over_exact"]["min"], 0),
        "ppc_lip_hi": rnd(s["lipschitz_over_exact"]["max"], 0),
    }


def ppc_cost_section():
    """Cost of the plan-pullback bound against the exact output-space distance
    (Appendix D.3, Appendix D.7, Table tab:ppccost); the assertions are the claims
    of the text."""
    import re as _re
    a = load("plan_pullback_cost.json")
    rows, k = a["rows"], a["latent_dim"]
    ms = sorted({r["m"] for r in rows})
    ns = sorted({r["N"] for r in rows})
    tanh = [r for r in rows if r["decoder"] == "tanh"]
    lin = [r for r in rows if r["decoder"] == "linear"]
    assert len(tanh) == len(lin) == len(ms) * len(ns) == len(rows) // 2
    assert all(r["bound"] >= r["exact"] * (1 - 1e-9) for r in rows)      # a bound
    sec = {(r["decoder"], r["m"], r["N"]): r["seconds"] for r in rows}
    # the cost-matrix step: faster in every row, but far below m/k
    cost = [r["speedup_cost_step"] for r in rows]
    assert min(cost) > 1
    assert all(r["speedup_cost_step"] < 0.2 * r["m"] / k for r in rows)
    # the latent matrix at the largest N whatever m, against the output-space
    # matrix at the smallest m, which has m/k times its arithmetic
    lat_top = [r["seconds"]["cost_latent"] for r in rows if r["N"] == ns[-1]]
    out_low = [r["seconds"]["cost_output"] for r in rows if r["m"] == ms[0] and r["N"] == ns[-1]]
    assert max(lat_top) < 1.15 * min(lat_top)                           # "whatever m"
    assert max(lat_top) < min(out_low) < ms[0] / k * min(lat_top)       # far from m/k
    # the assignment: harder on the latent costs of the saturating decoder,
    # about as hard for the linear control
    asg_t = [r["assignment_ratio"] for r in tanh]
    asg_l = [r["assignment_ratio"] for r in lin]
    assert min(asg_t) > 1.5 and 0.8 < min(asg_l) and max(asg_l) < 1.25
    # overall
    top = [r for r in tanh if r["m"] == ms[-1]]
    low = [r for r in tanh if r["m"] == ms[0]]
    assert all(r["speedup_total"] > 1 for r in top)                     # faster at the top m
    assert all(r["speedup_total"] < 1 for r in low)                     # slower at the lowest
    assert all(r["speedup_total"] > 1 for r in lin)                     # linear: faster
    # the bound saved at most the time of the output-space cost matrix
    assert all(r["seconds_exact"] - r["seconds_bound"] < r["seconds"]["cost_output"]
               for r in rows)
    # had the bound's cost-matrix step taken no time at all
    def free(r):
        t = r["seconds"]
        return r["seconds_exact"] / (t["decode"] + t["assign_latent"])
    assert all(free(r) < 1 for r in low)                                # still slower
    free_max = max(free(r) for r in rows)
    assert free_max < 4                                                 # a small factor
    # the example: the top cell of the saturating decoder
    ex = sec[("tanh", ms[-1], ns[-1])]
    assert ex["pair"] > ex["cost_latent"]                               # the N distances matter
    cpu = " ".join(_re.sub(r"\((R|TM)\)", "", a["cpu"]).split())

    def cell(r):
        return [f1(r["speedup_cost_step"]), f2(r["assignment_ratio"]), f2(r["speedup_total"])]

    body = []
    for m in ms:
        if body:
            body.append("\\addlinespace")
        for N in ns:
            t = [r for r in tanh if r["m"] == m and r["N"] == N][0]
            li = [r for r in lin if r["m"] == m and r["N"] == N][0]
            body.append(" & ".join([thousands(m), thousands(N)] + cell(t) + cell(li)) + " \\\\")
    table = "\n".join([
        "\\begin{tabular}{rrcccccc}", "\\toprule",
        " & & \\multicolumn{3}{c}{saturating decoder} & \\multicolumn{3}{c}{linear decoder} \\\\",
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
        "$m$ & $N$ & cost step & assignment & total & cost step & assignment & total \\\\",
        "\\midrule"] + body + ["\\bottomrule", "\\end{tabular}"])

    out = {
        "ppc_k": str(k),
        "ppc_hidden": str(a["hidden"]),
        "ppc_threads": word(a["threads"]),
        "ppc_repeats": word(a["repeats"]),
        "ppc_cpu": cpu,
        "ppc_m_min": thousands(ms[0]), "ppc_m_max": thousands(ms[-1]),
        "ppc_n_min": thousands(ns[0]), "ppc_n_max": thousands(ns[-1]),
        "ppc_mk_lo": thousands(ms[0] // k), "ppc_mk_hi": thousands(ms[-1] // k),
        "ppc_cost_lo": f1(min(cost)), "ppc_cost_hi": f1(max(cost)),
        "ppc_lat_top": span(lat_top, f2),
        "ppc_out_low": span(out_low, f1),
        "ppc_free_max": f1(free_max),
        "ppc_ratio_tanh": span([r["bound_over_exact"] for r in tanh], f3),
        "ppc_ratio_lin": span([r["bound_over_exact"] for r in lin], f3),
        "ppc_ex_cost_exact": f1(ex["cost_output"]),
        "ppc_ex_asg_exact": f1(ex["assign_output"]),
        "ppc_ex_lat": f2(ex["cost_latent"]),
        "ppc_ex_pair": f1(ex["pair"]),
        "ppc_ex_asg_bound": f1(ex["assign_latent"]),
        "table_ppc_cost": table,
    }
    for name, vals, fmt in (("ppc_asg_tanh", asg_t, f1), ("ppc_asg_lin", asg_l, f2),
                            ("ppc_tot_top", [r["speedup_total"] for r in top], f2),
                            ("ppc_slow_low", [1.0 / r["speedup_total"] for r in low], f1),
                            ("ppc_tot_lin", [r["speedup_total"] for r in lin], f2)):
        out[name] = span(vals, fmt)
    return out


def pv_section():
    """The floor law beyond its fitting grid (Appendix C.2 and C.4, letter F4):
    the floor measured on rows outside the pool against the fitted law, and the
    calibrated prescription interval against the size of the measurement, on the
    qualifying cells; the assertions are the claims of the text."""
    a = load("prescription_validation.json")
    rows = [r for r in a["rows"] if r["qualifies"]]
    beyond = [r for r in rows if r["beyond_grid"]]
    edge = [r for r in rows if not r["beyond_grid"]]
    sb, se = a["summary"]["beyond_grid"], a["summary"]["edge_of_grid"]
    assert sb["cases"] == len(beyond) and se["cases"] == len(edge)
    gmax = {r["grid_max"] for r in rows}
    assert len(gmax) == 1
    gmax = gmax.pop()
    n_edge = sorted({r["n"] for r in edge})
    n_beyond = sorted({r["n"] for r in beyond})
    assert len(n_edge) == 1 and len(n_beyond) == 2 and n_beyond[0] >= 2 * gmax
    # every cell measured beyond the grid was measured at its edge too
    assert {r["dataset"] for r in beyond} <= {r["dataset"] for r in edge}

    # the cells whose outside rows stay near the range of the pool, and the one
    # whose outside rows lie far beyond it
    ratio = {r["dataset"]: r["outside_max_norm"] / r["pool_max_norm"] for r in rows}
    near = sorted({t for t, v in ratio.items() if v < 2}, key=str.lower)
    far = sorted({t for t, v in ratio.items() if v > 100})
    assert len(far) == 1 and len(near) + len(far) == len(ratio)
    far = far[0]
    ok = [r for r in beyond if r["dataset"] in near]
    assert len({r["dataset"] for r in ok}) == 2 and ok

    # at the edge of the grid
    e_near = [r for r in edge if r["dataset"] in near]
    edge_err = max(abs(r["relative_error"]) for r in e_near)
    assert edge_err < 0.02 and all(r["covered_envelope"] for r in edge)
    edge_cov = sum(r["covered"] for r in edge)
    assert 0 < edge_cov < len(edge)
    # beyond it, where the outside rows resemble the pool
    err = [r["relative_error"] for r in ok]
    size = max(abs(r["point_over_n"] - 1) for r in ok)
    assert max(abs(e) for e in err) < 0.03 and size < 0.15
    assert not any(r["covered"] for r in ok) and all(r["covered_envelope"] for r in ok)
    # the cell whose outside rows lie far beyond the pool
    fr = [r for r in rows if r["dataset"] == far]
    out_norm, pool_norm = fr[0]["outside_max_norm"], fr[0]["pool_max_norm"]
    top = n_beyond[-1]
    d_top = sorted(s_["d"] for s_ in a["solves"] if s_["tag"] == far and s_["n"] == top)
    assert len(d_top) == 2
    # the replicate that drew the farthest row is at that row's distance / sqrt(n)
    assert abs(d_top[-1] / (out_norm / top ** 0.5) - 1) < 1e-3
    pred_top = [r for r in fr if r["n"] == top][0]["predicted_floor"]
    assert d_top[0] > pred_top
    lo = n_beyond[0]
    pred_lo = [r for r in fr if r["n"] == lo][0]["predicted_floor"]
    d_lo = [s_["d"] for s_ in a["solves"] if s_["tag"] == far and s_["n"] == lo]
    exc_lo = [d / pred_lo - 1 for d in d_lo]
    assert min(exc_lo) > 0          # every replicate beyond the grid exceeded the law
    times = int(round(n_beyond[-1] / gmax))
    assert abs(n_beyond[-1] / gmax - times) < 0.15
    return {
        "pv_n_edge": thousands(n_edge[0]),
        "pv_n_lo": thousands(n_beyond[0]),
        "pv_n_hi": thousands(n_beyond[-1]),
        "pv_grid_max": thousands(gmax),
        "pv_times": word(times),
        "pv_cells": word(len(edge)),
        "pv_cells_beyond": word(sb["cells"]),
        "pv_edge_err": pct1(edge_err),
        "pv_edge_ok": word(len(e_near)),
        "pv_edge_cov": word(edge_cov),
        "pv_ok_cells": " and ".join(f"\\texttt{{{t}}}" for t in near
                                    if t in {r["dataset"] for r in ok}),
        "pv_ok_range": f1(max(ratio[t] for t in {r["dataset"] for r in ok})),
        "pv_ok_err": f"{spct1(min(err))} to {spct1(max(err))}",
        "pv_ok_size": pct0(size),
        "pv_ok_cases": word(len(ok)),
        "pv_mb_cell": far,
        "pv_mb_out": thousands(int(round(out_norm))),
        "pv_mb_pool": str(int(round(pool_norm))),
        "pv_mb_rep": thousands(int(round(d_top[-1]))),
        "pv_mb_clean": f2(d_top[0]),
        "pv_mb_pred": f2(pred_top),
        "pv_mb_exc": f"{pct0(min(exc_lo))} to {pct0(max(exc_lo))}",
    }


def reporting_section():
    """Skill endpoints and resampled real rows through evaluate (Section 6.1)."""
    r = load("reporting_endpoints.json")
    sk, ts, cfg = r["skill_T1"], r["t_self_over_floor"], r["config"]
    return {
        "rep_rho": rnd(cfg["rho"], 1),
        "rep_R": str(cfg["R"]),
        "rep_fresh": f3(sk["fresh draw"]["median"]),
        "rep_fresh_lo": f3(sk["fresh draw"]["min"]),
        "rep_fresh_hi": f3(sk["fresh draw"]["max"]),
        "rep_t2": f2(sk["T2 sample"]["median"]),
        "rep_t1": f2(sk["T1 sample"]["median"]),
        "rep_t0": signed(sk["T0 sample"]["median"], 2),
        "rep_tself_out": f2(ts["disjoint_remainder"]["median"]),
        "rep_tself_all": f2(ts["whole_sample"]["median"]),
    }


def copula_section():
    """Worked examples on Gaussian copulas (Sections 2 and 4.5, Appendix C.6)."""
    c = load("copula_examples.json")
    law, sl, ss = c["floor_law"]["law"], c["sliced_exponent"], c["sliced_same_law"]
    assert not law["admissible"]                                   # the text says so
    return {
        "cop_r2": f3(law["r2"]),
        "cop_quad_p": f3(law["quad_p"]),
        "cop_deff": f2(sl["d_eff_exact"]),
        "cop_sl_deff": f2(sl["d_eff_sliced"]),
        "cop_sl_n": thousands(ss["n"]),
        "cop_sl_d": str(ss["d"]),
        "cop_sl_seeds": word(ss["seeds"]),
        "cop_sl_smaller": pct0(ss["smaller_by"]),
        "cop_clip": pct_span(c["unbiased_statistics"]["range_all"]),
    }


def stress_section():
    """Implementation checks through certgen.evaluate (Sections 4.4 and 5.2, Appendix C.6)."""
    s = load("stress_tests.json")
    mem, fresh = s["memorisation"]["memoriser_subset"], s["memorisation"]["fresh_draw"]
    assert not mem["valid"] and fresh["valid"]                 # the text says so
    g = s["goodness_of_fit_power"]["by_grid_length"]
    cut_key = [k for k in g[0] if k.startswith("rejection_fixed_cut_")][0]
    cut = cut_key.split("_")[3]
    proxy = s["mdd_proxy"]["cells"]
    ratios = [c[k] for c in proxy for k in ("ratio_floor_level", "ratio_level_scaled")]
    return {
        "stress_mem_p": f2(mem["p_hi"]),
        "stress_mem_skill": f2(mem["skill_T1"]),
        "stress_mem_ndr": f1(mem["near_duplicate_ratio"]),
        "stress_fresh_ndr": f1(fresh["near_duplicate_ratio"]),
        "stress_r2_power": pct0(max(x["power_r2"] for x in g)),
        "stress_cut": cut,
        "stress_cut_null": pct0(max(x[cut_key] for x in g)),
        "stress_proxy": f2(max(max(ratios), 1 / min(ratios))),
    }


def level_section():
    """Level of the permutation test for every statistic (Section 4.5)."""
    lv = load("inference_checks.json")["permutation_level"]
    rates = list(lv["upper"].values()) + list(lv["lower"].values())
    return {"stat_level_lo": pct1(min(rates)), "stat_level_hi": pct1(max(rates)),
            "stat_level_trials": thousands(lv["trials"])}


def variance_section():
    """The variance-based rule on the benchmark cells (Sections 5.2 and 7.4)."""
    v = load("variance_rule.json")
    A, B = v["atlas"], v["beyond"]["rows"]
    tail = {r["dataset"]: r["tail_dominated"]
            for r in load("benchmark_floor_laws.json")["records"]}
    flat = [r for r in A["rows"] if r["slope_sd_pair2"] > -0.35]
    assert flat and all(tail[r["table"]] for r in flat)     # the text says so
    flat_tables = sorted({r["table"].split(":")[0] for r in flat})
    assert len(flat_tables) == 1

    def factor(xs):
        return max(max(xs), 1 / min(xs))
    ok = [r["measured_over_predicted_8000"] for r in B if r["fourth_moments_plausible"]]
    heavy = [r["measured_over_predicted_8000"] for r in B if not r["fourth_moments_plausible"]]
    return {
        "var_slope_median": signed(float(np.median([r["slope_sd_pair2"] for r in A["rows"]])), 2),
        "var_par_within": str(A["parametric"]["within_1.3"]),
        "var_par_total": str(A["parametric"]["n"]),
        "var_floor_within": str(A["floor_law"]["within_1.3"]),
        "var_floor_total": str(A["floor_law"]["n"]),
        "var_flat_n": word(len(flat)),
        "var_flat_table": flat_tables[0],
        "var_flat_factor": f1(max(x for r in flat
                                  for k, x in r["measured_over_predicted"].items()
                                  if k.startswith("parametric"))),
        "var_beyond_worst": f2(factor(ok)),
        "var_beyond_heavy": f2(factor(heavy)),
    }


def detectability_section():
    """The minimum detectable shift against measured power (Section 4.2, B.4)."""
    d = load("detectability.json")
    cells, tests = d["cells"], d["tests"]
    oracle = [c["predictions"]["top eigenvector"]["oracle_power"] for c in cells]
    perm = []
    for c in cells:
        dmin = c["predictions"]["top eigenvector"]["delta_min"]
        hit = [t for t in tests if t["law"] == c["law"] and t["n"] == c["n"]
               and t["alternative"] == "top eigenvector"
               and np.isclose(t["value"], dmin, rtol=1e-9)]
        assert len(hit) == 1
        perm.append(hit[0]["permutation_hi"])
    lams = sorted({t["value"] for t in tests if t["alternative"] == "dilation"})
    lam = lams[0]
    contract = [t for t in tests if t["alternative"] == "dilation"
                and np.isclose(t["value"], lam)]
    corr = [t["replicate_lo"] for t in contract if t["law"] == "corr_gaussian_d8"]
    return {
        "mds_power_oracle_lo": f2(min(oracle)),
        "mds_power_oracle_hi": f2(max(oracle)),
        "mds_power_perm_lo": f2(min(perm)),
        "mds_power_perm_hi": f2(max(perm)),
        "mds_n_cells": word(len(cells)),
        "mds_trials": str(d["trials"]),
        "mds_n_list": ", ".join(str(n) for n in sorted({c["n"] for c in cells})),
        "mds_n_perm": str(d["n_perm"]),
        "mds_contract_lam": rnd(lam, 1),
        "mds_contract_perm": pct_span([t["permutation_hi"] for t in contract]),
        "mds_contract_rep_lo": pct_span(corr),
    }


def equivalence_section():
    e = load("equivalence_test.json")
    lost = [r for r in e["rows"] if r["family"] in ("collapse", "low rank")]
    e = {**e, "rows": [r for r in e["rows"] if r not in lost]}
    bnd = [r for r in e["rows"] if r["location"] == "boundary" and r.get("trials", 0) > 0]
    free = [r["p_equiv|none|observed"] for r in bnd]
    deb = [r["p_equiv|geometric|observed"] for r in bnd]
    cover = [r["ucb_cover|observed"] for r in e["rows"] if r.get("trials", 0) > 0]
    rows = []
    for r in sorted(bnd, key=lambda r: (r["family"], r["margin_over_floor"])):
        rows.append([r["family"], f1(r["margin_over_floor"]),
                     f3(r["p_equiv|none|observed"]),
                     f3(r["p_equiv|geometric|observed"]),
                     f3(r["p_equiv|geometric|boundary"]),
                     f3(r["ucb_cover|observed"]), f3(r["cantelli_cover"])])
    body = tabular("lrccccc", ["family", "margin", "plug-in", "debiased",
                               "debiased, boundary sd", "bound covers",
                               "Theorem 1 covers"], rows).split("\n")
    # the test on the statistic's scale has its own block: its rates are not
    # those of either test above
    leg = {g["direction"]: f3(g["p_declare_equivalent"]) for g in e["legacy"]}
    assert list(leg) == ["first coordinate", "second coordinate", "diagonal"]
    extra = ["\\midrule",
             "\\multicolumn{7}{l}{a third test, on the statistic's scale, at translations on its "
             "boundary: rejection} \\\\",
             f"\\multicolumn{{7}}{{l}}{{rate {leg['first coordinate']} along the first coordinate, "
             f"{leg['second coordinate']} along the second, {leg['diagonal']} along the diagonal}} "
             "\\\\"]
    def cells(r):
        return " & ".join([f"{r['family']}, rank {r['rank']}", f1(r["margin_over_floor"]),
                           f3(r["p_equiv|none|observed"]), f3(r["p_equiv|geometric|observed"]),
                           f3(r["p_equiv|geometric|boundary"]), f3(r["ucb_cover|observed"]),
                           f3(r["cantelli_cover"])]) + " \\\\"
    lost.sort(key=lambda r: (r["family"], r["margin_over_floor"]))
    col = [cells(r) for r in lost]
    i = body.index("\\bottomrule")
    table = "\n".join(body[:i] + ["\\midrule"] + col + extra + body[i:])
    mild = lost[0]
    assert mild["rank"] == 6 and [r["rank"] for r in lost] == [6, 3, 1, 2]
    assert all(r["flagged"] == 1.0 for r in lost[1:]) and mild["flagged"] < 0.2
    allb = bnd + lost
    assert all(r["hybrid_sd_ratio"] > r["limit_sd_ratio"] for r in allb)
    mp = e["power_at_minimum_margin"]
    dr = {(d["family"], d["margin_over_floor"]): d["raised"] for d in e["drift_check"]}
    return {
        "eq_free_max": pct1(max(free)),
        "hy_all": span([r["hybrid_sd_ratio"] for r in allb], f2),
        "hy_lim": span([r["limit_sd_ratio"] for r in allb], f2),
        "ct_cover": pct1_span([r["cantelli_cover"] for r in allb]),
        "mp_trials": thousands(1000), "mp_free": pct0(mp["free"]), "mp_deb": pct0(mp["debiased"]),
        "eq_col_rows": "\n".join(col),
        "eq_col_deb": pct_span([r["p_equiv|geometric|observed"] for r in lost]),
        "eq_col_plug": pct1_span([r["p_equiv|none|observed"] for r in lost]),
        "eq_col_ucb": pct_span([r["ucb_cover|observed"] for r in lost]),
        "eq_col_flag": pct1(mild["flagged"]),
        "eq_col_lost": pct0(1 - mild["scale_ratio"]),
        "eq_col_mild": pct0(mild["p_equiv|geometric|observed"]),
        "eq_col_drift": pct1(dr["collapse", mild["margin_over_floor"]]),
        "eq_col_drift_family": pct1(dr["contraction", 1.0]),
        "eq_deb_lo": pct1(min(deb)),
        "eq_deb_hi": pct1(max(deb)),
        "eq_ucb_cover": pct0(min(cover)),
        "eq_d": str(e["d"]),
        "eq_n": str(e["n_per_side"]),
        "eq_trials": str(e["trials"]),
        "eq_mc_se": pct1(np.sqrt(0.05 * 0.95 / e["trials"])),
        "eq_legacy_min": pct1(min(g["p_declare_equivalent"] for g in e["legacy"])),
        "eq_legacy_max": pct1(max(g["p_declare_equivalent"] for g in e["legacy"])),
        "eq_legacy_sd_lo": f2(min(g["sd_ratio"] for g in e["legacy"])),
        "eq_legacy_sd_hi": f2(max(g["sd_ratio"] for g in e["legacy"])),
        "eq_margin_free": f2(e["minimum_establishable_margin"]["free"] / e["null"]["floor"]),
        "eq_margin_deb": f2(e["minimum_establishable_margin"]["debiased"] / e["null"]["floor"]),
        "table_equivalence": table,
    }


# --------------------------------------------------------------------------
# Section 5: comparing generators and planning sample size

def spec_section():
    p = load("curvature_test_power.json")
    out = {"spec_power_quad": f3(p["six_point_mean_power"]["quadratic"]),
           "spec_power_drift": f3(p["six_point_mean_power"]["drift"]),
           "spec_size_quad": f3(p["six_point_mean_size"]["quadratic"]),
           "spec_size_drift": f3(p["six_point_mean_size"]["drift"])}
    return out


# --------------------------------------------------------------------------
# Section 6: reporting

def skill_section():
    s = load("skill_scale.json")
    cells = sorted(s["cells"], key=lambda c: c["n"])
    first, last = cells[0], cells[-1]

    def err(kind):
        return max(abs(c["ratios"][g][kind] - c["ratios"][g]["truth_squared"])
                   for c in cells for g in c["ratios"])
    rows = []
    for c in cells:
        for g, r in c["ratios"].items():
            rows.append([thousands(c["n"]), g, signed(r["release_3_3"]),
                         signed(r["one-sided"]), signed(r["arithmetic"]),
                         signed(r["geometric"])])
    table = tabular("rlcccc", ["$n$", "generator", "distance scale", "one-sided",
                               "arithmetic", "geometric"], rows)
    return {
        "skill_r33_contract_125": signed(first["ratios"]["contraction"]["release_3_3"]),
        "skill_r33_contract_2000": signed(last["ratios"]["contraction"]["release_3_3"]),
        "skill_geo_err_max": f3(err("geometric")),
        "skill_arith_err_max": f3(err("arithmetic")),
        "skill_one_err_max": f2(err("one-sided")),
        "table_skill": table,
    }


# --------------------------------------------------------------------------
# Section 7: the benchmark study

def _dfmt(x):
    return "$\\infty$" if not np.isfinite(x) else f2(x)


def _pfmt(x):
    return "---" if x is None or not np.isfinite(x) else f3(x)


def benchmark_section():
    s = load("benchmark_floor_laws.json")
    summ = s["summary"]
    recs = s["records"]
    qual = set(summ["qualifying"])
    holm = set(summ["rejected_after_holm"])
    rows = []
    for r in recs:
        lo, hi = r["d_eff_ci90"]
        flags = "".join(f for f, c in (("T", r["tail_dominated"]),
                                       ("M", not r["decreasing"]),
                                       ("H", r["dataset"] in holm)) if c)
        rows.append([f"\\texttt{{{r['dataset']}}}", _dfmt(r["d_eff"]),
                     f"[{_dfmt(lo)}, {_dfmt(hi)}]", _pfmt(r["quad_p"]),
                     _pfmt(r["drift_p"]), _dfmt(r["d_wasserstein"]),
                     flags or "", "Q" if r["dataset"] in qual else ""])
    table = tabular("lccccccc", ["cell", "$\\deff$", "$90\\%$ interval", "$p$ quad.",
                                 "$p$ drift", "$\\dhat$", "flags", ""], rows)
    q = [r for r in recs if r["dataset"] in qual]
    # Section 7.2 says every non-decreasing floor is a standardised encoding of
    # a tail-dominated cell
    by = {r["dataset"]: r for r in recs}
    assert all(by[c]["encoding"] != "E1r" and by[c]["tail_dominated"]
               for c in summ["not_decreasing"])
    e1 = [r for r in recs if r["encoding"] == "E1"]
    e1r = [r for r in recs if r["encoding"] == "E1r"]
    return {
        "n_tables": word(len({r["source"] for r in recs})),
        "bench_n_cells": str(len(recs)),
        "bench_n_nondec": word(len(summ["not_decreasing"])),
        "bench_n_tail": str(len(summ["tail_dominated"])),
        "bench_n_rej": word(len(summ["rejected_at_005"])),
        "bench_n_rej_holm": word(len(summ["rejected_after_holm"])),
        "bench_n_adm": str(len(summ["admissible"])),
        "bench_n_qual": word(len(qual)),
        "bench_deff_lo": f2(min(r["d_eff"] for r in q)),
        "bench_deff_hi": f2(max(r["d_eff"] for r in q)),
        "bench_n_ci4": word(len(summ["d_eff_ci_contains_4"])),
        "bench_n_qual_e1r": word(sum(r["dataset"] in qual for r in e1r)),
        "bench_n_e1r": word(len(e1r)),
        "bench_n_qual_e1": word(sum(r["dataset"] in qual for r in e1)),
        "bench_n_e1": word(len(e1)),
        "bench_n_dim_consistent": str(sum(bool(r["estimators_consistent"]) for r in recs)),
        "table_floor_laws": table,
    }


def _cells_tt(cells):
    return _list_words([f"\\texttt{{{c}}}" for c in cells])


def wls_section():
    """Sensitivity of the benchmark floor laws to the weights and the level
    statistic (Section 3.7, Appendix C.6)."""
    d = load("floor_law_sensitivity.json")
    S = d["summary"]
    pub = {c["cell"]: c["qualifies_published"] for c in d["cells"]}
    q = [c for c, v in pub.items() if v]
    b = {r["dataset"]: r for r in load("benchmark_floor_laws.json")["records"]}

    def mm(cell):
        r = b[cell]
        return [float(np.median(v) / np.mean(v)) for v in
                (np.asarray(r["replicates"][str(int(n))], float) for n in r["n_grid"])]

    def flips(name, gained):
        return [c for c in S[name]["qualification_changes"] if pub[c] != gained]

    out = {"wls_n_qual": word(len(q))}
    for key, name in (("equal", "equal"), ("notop", "no top"), ("mean", "mean")):
        assert S[name]["qualifying_cells"] == len(q)
        out[f"wls_{key}_med"] = pct1(S[name]["median_abs_rel_change"])
        out[f"wls_{key}_max"] = pct1(S[name]["max_abs_rel_change"])
        out[f"wls_{key}_in"] = _cells_tt(flips(name, True))
        out[f"wls_{key}_out"] = _cells_tt(flips(name, False))
    worst = max((c for c in d["cells"] if c["qualifies_published"]),
                key=lambda c: abs(np.log(c["variants"]["mean"]["d_eff"]
                                         / c["variants"]["published"]["d_eff"])))["cell"]
    rest = [x for c in q if c != worst for x in mm(c)]
    out["wls_worst"] = f"\\texttt{{{worst}}}"
    out["wls_mm"] = span(rest, f3)
    out["wls_mm_worst"] = span(mm(worst), f2)
    return out


def atlas_section():
    a = load("resolution_atlas.json")
    sm = a["summary"]
    cell = {(c["table"], c["n_per_side"]): c for c in a["cells"]}
    lo_n, hi_n = min(a["n_grid"]), max(a["n_grid"])
    adult = cell[("adult:E1", lo_n)]
    return {
        "atlas_r_pair": str(a["r_pair"]),
        "atlas_rho_qual_median": f3(sm["rho2_qualifying"]["median"]),
        "atlas_rho_qual_lo": f3(sm["rho2_qualifying"]["min"]),
        "atlas_rho_qual_hi": f2(sm["rho2_qualifying"]["max"]),
        "atlas_frac_qual": pct0(sm["rho2_qualifying"]["frac_ge_1"]),
        "atlas_n_qual": str(sm["rho2_qualifying"]["cells"]),
        "atlas_rho_all_median": f2(sm["rho2_all"]["median"]),
        "atlas_frac_all": pct0(sm["rho2_all"]["frac_ge_1"]),
        "atlas_n_all": str(sm["rho2_all"]["cells"]),
        "atlas_letter_lo_n": f3(cell[("letter:E1", lo_n)]["rho2"]),
        "atlas_letter_hi_n": f3(cell[("letter:E1", hi_n)]["rho2"]),
        "atlas_adult_lo_n": f1(adult["rho2"]),
        "atlas_adult_hi_n": f2(cell[("adult:E1", hi_n)]["rho2"]),
        "intro_n": str(lo_n),
        "intro_gap": f3(adult["range2"]),
        "intro_sd": f3(adult["sd_pair2"]),
    }


def _law_name(law):
    kind, d = law.rsplit("_d", 1)
    return {"gaussian": "Gaussian", "corr_gaussian": "correlated Gaussian",
            "copula": "Gaussian copula"}[kind] + f", $d = {d}$"


def spec_smooth_section():
    """The specification tests end to end on smooth laws (Appendix C.6)."""
    s = load("curvature_test_size.json")
    cells = {c["law"]: c for c in s["cells"]}
    iso = [cells[k] for k in ("gaussian_d3", "gaussian_d4", "gaussian_d6")]
    multi = [cells[k] for k in ("corr_gaussian_d8", "copula_d6")]
    bend = [cells["gaussian_d12"]] + multi
    ratio = [c["q_sd_across_pools"] / c["q_sd_null"] for c in s["cells"]]
    shift = [c["q_mean"] / c["q_sd_null"] for c in bend]
    rows = [[_law_name(c["law"]), f2(c["d_eff_median"]), f2(c["reject_quadratic"]),
             f2(c["reject_drift"]), f2(c["reject_quadratic_eighth"]),
             f2(c["reject_drift_eighth"]), signed(c["q_mean"] / c["q_sd_null"], 2),
             f2(c["q_sd_across_pools"] / c["q_sd_null"])] for c in s["cells"]]
    table = tabular("lccccccc", ["law", "$\\deff$", "quad.", "drift", "quad.\\ $N/8$",
                                 "drift $N/8$", "mean $q$", "sd ratio"], rows)
    return {
        "spec_smooth_trials": str(s["trials_per_law"]),
        "spec_smooth_N": thousands(s["N"]),
        "spec_smooth_grid_lo": str(s["N"] // 64),
        "spec_smooth_grid_hi": thousands(s["N"] // 2),
        "spec_smooth_nrep": str(s["n_rep"]),
        "spec_smooth_boot": thousands(s["drift_boot"]),
        "spec_iso": span([c["reject_quadratic"] for c in iso], f2),
        "spec_d8": f2(cells["gaussian_d8"]["reject_quadratic"]),
        "spec_d12": f2(cells["gaussian_d12"]["reject_quadratic"]),
        "spec_dmax": str(max(int(k.rsplit("_d", 1)[1]) for k in cells
                             if k.startswith("gaussian_"))),
        "spec_multi": span([c["reject_quadratic"] for c in multi], f2),
        "spec_multi_adm": pct_span([1 - c["reject_quadratic"] for c in multi]),
        "spec_q_ratio": span(ratio, f2),
        "spec_shift": span(shift, f1),
        "table_spec_smooth": table,
    }


TAIL_LAWS = {"t3_d6": "Student-$t_3$, $d = 6$", "lognormal_d6": "lognormal, $d = 6$",
             "discrete_4x5": "four columns of five levels",
             "mixed_3b3g": "three binary, three Gaussian"}


def spec_tails_section():
    """The bootstrap null of the specification tests on heavy-tailed, discrete
    and mixed laws (Appendix C.2, Appendix C.6)."""
    s = load("specification_null_tails.json")
    smooth = load("curvature_test_size.json")
    assert (s["N"], s["n_rep"], s["drift_boot"]) == \
        (smooth["N"], smooth["n_rep"], smooth["drift_boot"])     # "the same protocol"
    c = {x["law"]: x for x in s["cells"]}
    heavy = [c["t3_d6"], c["lognormal_d6"]]
    dm = [c["discrete_4x5"], c["mixed_3b3g"]]
    # the text: on heavy tails the null understates the spread on the full grid
    # only, and on the discrete and mixed laws the spread matches on both grids
    assert all(x["full"]["sd_ratio"] > 1.25 and x["eighth"]["sd_ratio"] < 1 for x in heavy)
    assert all(0.85 < x[g]["sd_ratio"] < 1.1 for x in dm for g in ("full", "eighth"))
    rows = [[TAIL_LAWS[x["law"]], f2(x["full"]["d_eff_median"]),
             f2(x["full"]["reject_quadratic"]), f2(x["full"]["sd_ratio"]),
             signed(x["full"]["q_mean_over_null_sd"], 2),
             f2(x["eighth"]["reject_quadratic"]), f2(x["eighth"]["sd_ratio"]),
             signed(x["eighth"]["q_mean_over_null_sd"], 2)] for x in s["cells"]]
    table = tabular("lccccccc", ["law", "$\\deff$", "quad.", "sd ratio", "mean $q$",
                                 "quad.\\ $N/8$", "sd ratio $N/8$", "mean $q$ $N/8$"], rows)
    shift = [abs(x[g]["q_mean_over_null_sd"]) for x in dm for g in ("full", "eighth")]
    return {
        "tails_pools": str(s["trials_per_law"]),
        "tails_heavy_full": pct_span([x["full"]["reject_quadratic"] for x in heavy]),
        "tails_heavy_sd": span([x["full"]["sd_ratio"] for x in heavy], f2),
        "tails_heavy_eighth": pct_span([x["eighth"]["reject_quadratic"] for x in heavy]),
        "tails_heavy_sd_eighth": span([x["eighth"]["sd_ratio"] for x in heavy], f2),
        "tails_dm_sd": span([x[g]["sd_ratio"] for x in dm for g in ("full", "eighth")], f2),
        "tails_dm_full": pct_span([x["full"]["reject_quadratic"] for x in dm]),
        "tails_dm_eighth": pct_span([x["eighth"]["reject_quadratic"] for x in dm]),
        "tails_dm_shift": f1(max(shift)),
        "table_spec_tails": table,
    }


def halffit_section():
    """Agreement of the half-grid prescriptions, by encoding."""
    t = load("half_fit_ranges.json")["tables"]
    targets = sorted(int(k.split("=")[1]) for k in t[0]["targets"])
    e1r = [x["worst_ratio_wls"] for x in t if x["dataset"].endswith(":E1r")]
    other = [x["worst_ratio_wls"] for x in t if not x["dataset"].endswith(":E1r")]
    # the text claims agreement on every normal-score cell
    assert all(np.isfinite(v) for v in e1r)
    bad = sum(1 for v in other if not np.isnan(v) and v > 2)
    undefined = sum(1 for v in other if np.isnan(v))
    return {
        "hf_e1r_max": f2(max(e1r)),
        "hf_n_other": str(len(other)),
        "hf_n_bad": word(bad),
        "hf_n_undef": word(undefined),
        "hf_t_lo": thousands(targets[0]),
        "hf_t_hi": thousands(targets[-1]),
    }


# --------------------------------------------------------------------------
# Section 5 and Appendix B: the prescription interval under misspecification

def interval_section():
    m = load("interval_coverage.json")["misspecified"]
    rows = sorted(m["rows"], key=lambda r: r["median_se"])
    targets = sorted({int(k.rsplit("_", 1)[1]) for r in rows for k in r
                      if k.startswith("coverage_envelope_")})
    near, far = targets[0], targets[-1]
    top, mod = rows[0], rows[1:]          # highest precision first
    return {
        "iv_target_near": thousands(near),
        "iv_target_far": thousands(far),
        "iv_point_near": span([r[f"point_over_truth_median_{near}"] for r in rows], f2),
        "iv_point_far": span([r[f"point_over_truth_median_{far}"] for r in rows], f2),
        "iv_se_top": f2(top["median_se"]),
        "iv_se_mod": " and ".join(f2(r["median_se"]) for r in mod),
        "iv_pass_mod": pct_span([r["pass_rate"] for r in mod]),
        "iv_cov_near": pct_span([r[f"coverage_{near}"] for r in mod]),
        "iv_cov_far": pct_span([r[f"coverage_{far}"] for r in mod]),
        "iv_env_near": pct_span([r[f"coverage_envelope_{near}"] for r in mod]),
        "iv_env_far": pct_span([r[f"coverage_envelope_{far}"] for r in mod]),
        "iv_pass_top": pct1(top["pass_rate"]),
        "iv_env_near_top": pct0(top[f"coverage_envelope_{near}"]),
        "iv_env_far_top": pct0(top[f"coverage_envelope_{far}"]),
    }


# --------------------------------------------------------------------------
# Section 8: validation on trained generators

GEN_NAMES = {"copula": "copula", "gmm": "mixture", "vae": "autoencoder",
             "ddpm": "diffusion"}


def _list_words(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def trained_section():
    t = load("trained_generators.json")
    P, S, C = t["protocol"], t["summary"], t["cells"]
    cells = P["cells"]
    gens = P["generators"]["list"]
    top = str(max(P["n_grid"]))
    n_models = len(gens) * len(P["seeds"])
    n_pairs = n_models * (n_models - 1) // 2

    # the classes at the largest size: debiased squared distance, relative
    # floor and scale ratio
    # the range over the seeds goes on a line of its own below the mean
    rows = []
    for g in gens:
        row, below = [GEN_NAMES[g]], [""]
        for tag in cells:
            mods = [m for m in C[tag]["models"] if m["gen"] == g]
            ms = [m["by_n"][top] for m in mods]
            deb = [m["debiased_mean"] for m in ms]
            relf = np.mean([m["relative_floor"] for m in ms])
            scale = np.mean([m["scale_ratio"] for m in mods])
            row += [f3(np.mean(deb)), f2(relf), f2(scale)]
            below += [f"[{f3(min(deb))}, {f3(max(deb))}]", "", ""]
        rows.append(row)
        if g != "copula":
            rows.append(below)
    header = (" & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{\\texttt{{{tag}}}}}"
                                  for tag in cells) + " \\\\\n"
              + "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}"
                        for i in range(len(cells))) + "\n"
              + "generator & " + " & ".join("debiased & rel.\\ floor & scale"
                                             for _ in cells))
    table = "\n".join(["\\begin{tabular}{l" + "rcc" * len(cells) + "}", "\\toprule",
                       header + " \\\\", "\\midrule"]
                      + [" & ".join(r) + " \\\\" for r in rows]
                      + ["\\bottomrule", "\\end{tabular}"])

    # permutation test of each model against the data
    dist = {tag: sum(e["report"]["p_hi"] <= P["alpha"] for e in C[tag]["evaluate"])
            for tag in cells}

    # power calibration
    bins = S["power_calibration"]
    low, high, mid = bins[0], bins[-1], bins[1:-1]
    mid_text = _list_words([f"{f2(b['mean_observed'])} against {f2(b['mean_predicted'])}"
                            for b in mid])

    # training against sampling variance at the largest size
    ratio = {g: [C[tag]["classes"][g][top]["train_over_sampling"] for tag in cells]
             for g in gens}
    infl_vae, infl_other, limit_vae = [], [], []
    for tag in cells:
        for cc in C[tag]["class_comparisons"]:
            x = cc["by_n"][top]["inflation"]
            if "vae" in cc["classes"]:
                infl_vae.append(x)
                limit_vae.append(cc["mdd_limit_single_run"])
            else:
                infl_other.append(x)
    vae_hi = [r for r in ratio["vae"] if r > 1]

    # the copying test as a negative control
    flagged = [(tag, e["gen"], e["report"]["leakage"]["dcr_frac_ratio"])
               for tag in cells for e in C[tag]["evaluate"]
               if e["report"]["leakage"] and e["report"]["leakage"]["suspected"]]
    flag_cells = sorted({f[0] for f in flagged})
    assert {e["report"]["copying"] for tag in cells for e in C[tag]["evaluate"]
            if e["report"]["leakage"]["suspected"]} == {"close, not copied"}
    per_gen = {g: sum(1 for f in flagged if f[1] == g) for g in gens}
    seeds = len(P["seeds"])
    parts = []
    for g in gens:
        k = per_gen[g]
        if k:
            name = {"copula": "copulas", "gmm": "mixtures", "vae": "autoencoders",
                    "ddpm": "diffusion models"}[g]
            parts.append(f"all {word(seeds)} {name}" if k == seeds
                         else f"{word(k)} of the {word(seeds)} {name}")

    train = t["training"]
    secs = {g: float(np.median([r["train_seconds"] for r in train if r["gen"] == g]))
            for g in gens}

    # the corrected distance across sizes (release 5.0.0)
    cor = {tag: C[tag]["corrected"] for tag in cells}
    first, last = cells[0], cells[1:]
    assert first == "letter:E1"
    scale = {g: [cor[tag]["classes"][g]["scale_ratio"] for tag in cells] for g in gens}
    lcls = cor[first]["classes"]
    drift_l = [lcls[g]["drift_over_mdd"] for g in gens]
    drift_o = [cor[tag]["classes"][g]["drift_over_mdd"] for tag in last for g in gens]
    slope_l = [m["slope"] for m in cor[first]["models"]]
    slope_o = [m["slope"] for tag in last for m in cor[tag]["models"]]
    lo_n, hi_n = str(min(P["n_grid"])), top
    ss = S["sign_stability"]
    assert ss["flips_between_ends"] == 0 and ss["flips_between_two_sizes"] == 0
    assert all(d > 1 for d in drift_l) and max(abs(d) for d in drift_o) < 1
    below = [g for g in gens if max(scale[g]) < 0.81]          # the warning threshold
    assert below == ["vae"]
    new = {
        "trained_scale_vae": span(scale["vae"], f2),
        "trained_scale_ddpm": span(scale["ddpm"], f2),
        "trained_scale_gmm": span(scale["gmm"], f2),
        "trained_scale_copula": span(scale["copula"], f2),
        "trained_letter_scale": span([lcls[g]["scale_ratio"] for g in gens], f2),
        "trained_letter_relf": span([lcls[g]["relative_floor"][hi_n] for g in gens], f2),
        "trained_cop_relf_lo": f2(lcls["copula"]["relative_floor"][lo_n]),
        "trained_cop_relf_hi": f2(lcls["copula"]["relative_floor"][hi_n]),
        "trained_drift_letter": span(drift_l, f1),
        "trained_drift_rel_letter": pct_span([lcls[g]["drift_relative"] for g in gens]),
        "trained_drift_z_letter": span([lcls[g]["max_abs_drift_z"] for g in gens],
                                       lambda x: rnd(x, 0)),
        "trained_slope_letter": span(slope_l, f2),
        "trained_drift_other": f2(max(abs(d) for d in drift_o)),
        "trained_slope_other": span(slope_o, f2),
        "trained_mdd_letter": f2(cor[first]["mdd_top"]),
        "trained_ends_pairs": str(ss["pairs_resolvable_at_ends"]),
        "trained_two_pairs": thousands(ss["pairs_resolvable_at_two_sizes"]),
    }
    # release 5.1.0: dependence of the size tests, the finite pool, the pilot
    # by pair of classes, and the uncertainty of the training ratios
    sz = S["size_identical_pairs"]
    byc = S["sd_obs_over_pred_by_class_pair"]
    cv = [r for r in byc if r["classes"] == "copula-vae"]
    above = [r for r in byc if r["median"] > 1]
    assert {r["classes"] for r in above} <= {"copula-vae", "copula-ddpm", "gmm-vae"}
    ci = {tag: C[tag]["classes"]["vae"][top]["train_over_sampling_ci90"] for tag in cells}
    dfs = {C[tag]["classes"]["vae"][top]["df_seed"] for tag in cells}
    assert len(dfs) == 1
    new.update({
        "trained_size_blocks": str(sz["blocks"]),
        "trained_size_per_block": str(sz["tests_per_block"]),
        "trained_size_boot_lo": pct1(sz["ci95_cluster_bootstrap"][0]),
        "trained_size_boot_hi": pct1(sz["ci95_cluster_bootstrap"][1]),
        "trained_size_deff": f2(sz["design_effect"]),
        "trained_sd_fpc_med": f2(S["sd_obs_fpc_over_pred"]["median"]),
        "trained_clt_fpc_med": f2(S["se_clt_over_sd_obs_fpc"]["median"]),
        "trained_ref_share": f2(S["reference_share"]["median"]),
        "trained_pilot_cv_adult": f2(next(r["median"] for r in cv if r["cell"] == "adult:E1")),
        "trained_pilot_cv_census": f2(next(r["median"] for r in cv
                                           if r["cell"] == "census-income:E1")),
        "trained_pilot_cv_max": f2(max(r["max"] for r in cv)),
        "trained_pilot_above": word(len(above)),
        "trained_pilot_groups": word(len(byc)),
        "trained_df_seed": word(dfs.pop()),
        "trained_vae_ci_letter": f"{f1(ci['letter:E1'][0])}--{f1(ci['letter:E1'][1])}",
        "trained_vae_ci_adult": f"{f1(ci['adult:E1'][0])}--{f1(ci['adult:E1'][1])}",
    })
    V, D = P["generators"]["vae"], P["generators"]["ddpm"]
    return {
        "trained_middle": P["selection"]["middle"],
        "trained_n_train": thousands(P["n_train"]),
        "trained_seeds": word(seeds),
        "trained_gmm_k": str(P["generators"]["gmm_components"]),
        "trained_n0": str(P["n0"]),
        "trained_grid": ", ".join(thousands(n) for n in P["n_grid"]),
        "trained_reps": str(P["replicates"]),
        "trained_n_models": str(n_models),
        "trained_n_pairs": str(n_pairs),
        "trained_top_n": thousands(int(top)),
        "table_trained": table,
        "trained_eval_n": thousands(P["eval_n"]),
        "trained_dist": _list_words([f"{dist[tag]} on \\texttt{{{tag}}}" for tag in cells]),
        # spread and level
        "trained_sd_med": f2(S["sd_obs_over_pred"]["median"]),
        "trained_sd_q10": f2(S["sd_obs_over_pred"]["q10"]),
        "trained_sd_q90": f2(S["sd_obs_over_pred"]["q90"]),
        "trained_sd_atn_med": f2(S["sd_obs_over_pilot_at_n"]["median"]),
        "trained_clt_med": f2(S["se_clt_over_sd_obs"]["median"]),
        "trained_clt_q10": f2(S["se_clt_over_sd_obs"]["q10"]),
        "trained_clt_q90": f2(S["se_clt_over_sd_obs"]["q90"]),
        "trained_size_rate": pct1(S["size_identical_pairs"]["rate"]),
        "trained_size_lo": pct1(S["size_identical_pairs"]["ci95"][0]),
        "trained_size_hi": pct1(S["size_identical_pairs"]["ci95"][1]),
        "trained_size_tests": thousands(S["size_identical_pairs"]["tests"]),
        # predicted against observed resolvability
        "trained_pairs_total": thousands(S["sd_obs_over_pred"]["n"]),
        "trained_power_err": f3(S["mean_abs_power_error"]),
        "trained_low_bin": pct0(low["bin"][1]),
        "trained_low_obs": pct1(low["mean_observed"]),
        "trained_low_pred": pct1(low["mean_predicted"]),
        "trained_high_bin": pct0(high["bin"][0]),
        "trained_high_obs": pct1(high["mean_observed"]),
        "trained_high_pred": pct1(high["mean_predicted"]),
        "trained_mid_bins": mid_text,
        # release 5.1.0: declared on one half of the replicates, power on the
        # other (cross-fitted), in place of the in-sample classification
        "trained_declared": thousands(S["declared_resolvable_cross_fitted"]["half_evaluations"]),
        "trained_declared_power": f3(
            S["declared_resolvable_cross_fitted"]["mean_observed_power"]),
        "trained_undeclared": thousands(
            S["declared_unresolvable_cross_fitted"]["half_evaluations"]),
        "trained_undeclared_power": f3(
            S["declared_unresolvable_cross_fitted"]["mean_observed_power"]),
        "trained_halves_total": thousands(
            S["declared_resolvable_cross_fitted"]["half_evaluations"]
            + S["declared_unresolvable_cross_fitted"]["half_evaluations"]),
        # training against sampling variance
        "trained_vae_ratio": span(vae_hi, f1),
        "raw_vae": " and ".join(f1(C[t]["classes"]["vae"][top]["raw"]["train_over_sampling"])
                                for t in ("letter:E1", "adult:E1")),
        "deb_vae": " and ".join(f1(C[t]["classes"]["vae"][top]["train_over_sampling"])
                                for t in ("letter:E1", "adult:E1")),
        "trained_vae_ratio_low": f2(min(ratio["vae"])),
        "trained_gmm_ratio": span(ratio["gmm"], f2),
        "trained_ddpm_ratio": f2(max(ratio["ddpm"])),
        "trained_infl_vae": f1(max(infl_vae)),
        "trained_infl_other": f2(max(infl_other)),
        "trained_limit_vae": span(limit_vae, f2),
        # copying test
        "trained_leak_flagged": str(len(flagged)),
        "trained_leak_models": str(n_models * len(cells)),
        "trained_leak_cells": _list_words([f"\\texttt{{{c}}}" for c in flag_cells]),
        "trained_leak_detail": _list_words(parts),
        "trained_leak_ndr": span([f[2] for f in flagged], f1),
        # appendix
        "trained_vae_epochs": str(V["epochs"]),
        "trained_vae_batch": str(V["batch"]),
        "trained_vae_hidden": str(V["hidden"]),
        "trained_vae_latent": str(V["latent"]),
        "trained_ddpm_T": thousands(D["T"]),
        "trained_ddpm_steps": thousands(D["steps"]),
        "trained_ddpm_hidden": str(D["hidden"]),
        "trained_ddpm_sample": str(D["sample_steps"]),
        "trained_ddpm_batch": str(D["batch"]),
        "trained_secs_vae": f1(secs["vae"]),
        "trained_secs_ddpm": thousands(round(secs["ddpm"])),
        "trained_secs_gmm": f1(secs["gmm"]),
        "trained_eval_perm": str(P["eval_perm"]),
        **new,
    }


# --------------------------------------------------------------------------
# Appendix D: what finite samples allow one to certify

def bounded_section():
    """The finite-sample bound of Proposition 9 (iii) against the asymptotic
    one on the trained generators (Section 4.3, Appendix B.8)."""
    b = load("bounded_bound.json")
    P = load("trained_generators.json")["protocol"]
    assert b["n"] == max(P["n_grid"])         # the text: at n = trained_top_n
    assert all(len(c["models"]) == 20 for c in b["cells"].values())   # "twenty models"
    S = {t: c["summary"] for t, c in b["cells"].items()}
    others = [t for t in S if not t.startswith("letter")]
    # the text names the tables: the smaller ratio on adult, the larger on census-income
    assert min(others, key=lambda t: S[t]["ucb_ratio_median"]) == "adult:E1"
    assert max(others, key=lambda t: S[t]["ucb_ratio_median"]) == "census-income:E1"
    return {
        "bnd_letter": f2(S["letter:E1"]["ucb_ratio_median"]),
        "bnd_letter_range": span(S["letter:E1"]["ucb_ratio_range"], f2),
        "bnd_letter_margin": rnd(S["letter:E1"]["margin_ratio_median"], 0),
        "bnd_max": f2(max(S[t]["ucb_ratio_median"] for t in others)),
        "bnd_min_other": f2(min(S[t]["ucb_ratio_median"] for t in others)),
        "bnd_n_equal": sci(S["letter:E1"]["n_equal_margin_median"], 0),
    }


def certify_section():
    d = load("direct_floor_ratios.json")
    q = [r for r in d["rows"] if r["qualifies"]]
    r_top = [r["r_direct_top"] for r in q]
    resid = [r["table_residual_top"] for r in q]
    s = d["summary"]                      # cross-check of the stored summary
    assert s["qualifying"] == len(q)
    assert np.isclose(s["max_r_qualifying"], max(r_top))
    assert np.isclose(s["min_r_qualifying"], min(r_top))
    return {
        "dr_n_qual": word(len(q)),
        "dr_min": f3(min(r_top)),
        "dr_max": f3(max(r_top)),
        "dr_resid_lo": spct1(min(resid)),
        "dr_resid_hi": spct1(max(resid)),
    }


def formal_section():
    """The Lean developments (Section 9 and Appendix E)."""
    br = load("lean_bridge_build.json")
    ps = br["paper_statements"]
    assert ps["names"] == ps["pinned"]
    classical = ps["axioms"]["propext, Classical.choice, Quot.sound"]
    core = load("lean_build.json")
    assert core["status"] == "clean" and core["warnings"] == 0
    return {
        "lean_core_pinned": str(core["pinned_results"]),
        "lean_bridge_modules": str(len(br["modules"])),
        "lean_statements": str(ps["pinned"]),
        "lean_statements_classical": str(classical),
        "lean_statements_fewer": word(ps["pinned"] - classical),
    }


def near_section():
    """The rule near its threshold (Section 8, release 5.2.0)."""
    S = load("trained_generators.json")["summary"]
    N, F, E = S["near_threshold"], S["declared_far"], S["second_stage"]
    by = {t: c["mean_observed_power"] for t, c in N["by_cell"].items()}
    assert min(by, key=by.get) == "adult:E1" and max(by, key=by.get) == "letter:E1"
    err = E["mean_abs_power_error"]
    assert err["potentials_10"] < err["sd_10"] < err["pilot_T1"] < err["potentials_1"]
    assert F["from_multiple"] == 2.0
    return {
        "near_n": str(N["half_evaluations"]),
        "near_lo": f1(N["window"][0]), "near_hi": f2(N["window"][1]),
        "near_obs": f2(N["mean_observed_power"]), "near_pred": f2(N["mean_predicted_power"]),
        "near_letter": f2(by["letter:E1"]), "near_census": f2(by["census-income:E1"]),
        "near_adult": f2(by["adult:E1"]),
        "near_far_share": pct0(F["share_of_declared"]),
        "near_decl_pred": f3(S["declared_predicted_power"]),
        "second_pilot": f3(err["pilot_T1"]), "second_ten": f3(err["potentials_10"]),
        "second_one": f3(err["potentials_1"]), "second_sd": f3(err["sd_10"]),
    }


VB_NAMES = {"cube1": "cube, $p = 1$", "cube2": "cube, $p = 2$", "cube3": "cube, $p = 3$",
            "cube5": "cube, $p = 5$", "cube8": "cube, $p = 8$",
            "gauss5": "Gaussian, $p = 5$", "bits4": "four fair bits",
            "cube3_shift": "cube, translated", "gauss5_scale": "Gaussian, dilated",
            "bits4_bias": "four bits, biased"}


def variance_bound_section():
    """Theorem 1 against measurement (Section 3.9, Appendix B)."""
    r = load("variance_bound.json")
    P, B, O = r["protocol"], r["bound"], {o["case"]: o for o in r["order"]}
    ns = P["bound_ns"]
    same = [c for c, (p, _, q) in P["cases"].items() if p == q]
    get = {(b["case"], b["n"]): b for b in B}
    assert all((b["bound_over_var"] - 1) / b["bound_over_var_se"] > -2 for b in B)
    miss = {b["case"]: 0.0 for b in B}
    for b in B:
        miss[b["case"]] = max(miss[b["case"]], b["miss_cantelli"])
    # the text: misses only for the uniform law on an interval
    assert miss["cube1"] > 0 and all(v == 0 for c, v in miss.items() if c != "cube1")
    cubes = ["cube1", "cube2", "cube3", "cube5", "cube8"]
    for c in cubes[2:]:
        assert O[c]["slope"] < O[c]["theorem_exponent"] - 3 * O[c]["slope_se"]
    rows = []
    for c in P["cases"]:
        rows.append([VB_NAMES[c]] + [f1(get[c, n]["bound_over_var"]) for n in ns]
                    + [f1(get[c, n]["plugin_over_var"]) for n in ns]
                    + [f"${f2(O[c]['slope'])}$" if c in O else "---"])
    k = len(ns)
    header = (f" & \\multicolumn{{{k}}}{{c}}{{bound / variance}} & "
              f"\\multicolumn{{{k}}}{{c}}{{plug-in / variance}} & \\\\\n"
              f"\\cmidrule(lr){{2-{k + 1}}}\\cmidrule(lr){{{k + 2}-{2 * k + 1}}}\n"
              "law & " + " & ".join(str(n) for n in ns) + " & "
              + " & ".join(str(n) for n in ns) + " & slope")
    table = "\n".join(["\\begin{tabular}{l" + "c" * (2 * k + 1) + "}", "\\toprule",
                       header + " \\\\", "\\midrule"]
                      + [" & ".join(x) + " \\\\" for x in rows[:len(same)]]
                      + ["\\midrule"] + [" & ".join(x) + " \\\\" for x in rows[len(same):]]
                      + ["\\bottomrule", "\\end{tabular}"])
    return {
        "vb_n_lo": str(min(ns)), "vb_n_hi": str(max(ns)),
        "vb_ns": ", ".join(str(n) for n in ns), "vb_reps": str(P["bound_replicates"]),
        "vb_same": span([b["bound_over_var"] for b in B if b["case"] in same], f1),
        "vb_diff": span([b["bound_over_var"] for b in B if b["case"] not in same], f1),
        "vb_se": span([b["bound_over_var_se"] for b in B], f2),
        "vb_plug_min": f2(min(b["plugin_over_var"] for b in B)),
        "vb_miss_max": pct1(max(miss.values())),
        "vb_order_reps": thousands(P["order_replicates"]),
        "vb_order_hi": thousands(max(P["order_ns"])),
        "vb_slopes": ", ".join(f"${f2(O[c]['slope'])}$" for c in cubes),
        "vb_exponents": ", ".join(f"${f2(O[c]['theorem_exponent'])}$" for c in cubes),
        "vb_slope_se": f3(max(o["slope_se"] for o in r["order"])),
        "vb_slope_bits": f"${f2(O['bits4']['slope'])}$",
        "vb_factor": f2(P["cantelli"] / P["z"]),
        "table_varbound": table,
    }


def unequal_section():
    """More generated rows than real rows (Section 5.3, Appendix B)."""
    u = load("unbalanced_design.json")
    P, cells = u["protocol"], u["cells"]
    Ks = P["ks"]
    assert list(Ks) == [1, 2, 4]
    D = np.array([c["mean_d2"] for c in cells])              # cell, model, K
    assert (np.diff(D, axis=2) < 0).all()                    # falls for every model
    pairs = [(c["tag"], p) for c in cells for p in c["pairs"]]
    q = u["stored_saving_quantiles_10_50_90"]
    rows, last = [], None
    for tag, p in pairs:
        rows.append([f"\\texttt{{{tag}}}" if tag != last else "",
                     "--".join(GEN_NAMES[g] for g in p["pair"]), f2(p["reference_share"]),
                     f2(p["sd_over_k1"][1]), f2(p["predicted"][1]),
                     f2(p["sd_over_k1"][2]), f2(p["predicted"][2])])
        last = tag
    table = "\n".join(
        ["\\begin{tabular}{llccccc}", "\\toprule",
         " & & & \\multicolumn{2}{c}{$K = 2$} & \\multicolumn{2}{c}{$K = 4$} \\\\",
         "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
         "cell & pair & $\\varrho$ & observed & predicted & observed & predicted \\\\",
         "\\midrule"] + [" & ".join(x) + " \\\\" for x in rows]
        + ["\\bottomrule", "\\end{tabular}"])
    ob = u["observed_over_predicted"]["4"]
    assert ob["median"] < 1                                  # "mostly larger than predicted"
    assert (q["4"][1] - 1) > 0.5 * (q["limit"][1] - 1)       # "more than half of the saving"
    return {
        "ub_n": str(P["n_real"]), "ub_reps": str(P["replicates"]),
        "ub_pairs": str(len(pairs)),
        "ub_fall": pct_span((1 - D[:, :, -1] / D[:, :, 0]).ravel().tolist()),
        "ub_obs4": span([p["sd_over_k1"][2] for _, p in pairs], f2),
        "ub_ratio4": span([ob["min"], ob["max"]], f2),
        "ub_ratio4_med": f2(ob["median"]),
        "ub_stored": str(u["stored_pairs"]),
        "ub_s2": f2(q["2"][1]), "ub_s4": f2(q["4"][1]), "ub_s8": f2(q["8"][1]),
        "ub_slim": f2(q["limit"][1]),
        "ub_slim_q": f"{f2(q['limit'][0])} and {f2(q['limit'][2])}",
        "ub_sd_se": pct0(1 / np.sqrt(2 * (P["replicates"] - 1))),
        "table_unequal": table,
    }


def more_table():
    """The primary outcome on every cell of the two studies, and the same outcome
    with the pilot on the trained models (Section 8.3)."""
    r = load("trained_generators_more.json")
    tails = {x["cell"]: x for x in load("tail_columns.json")["rows"]}
    rows, last, least = [], None, r["protocol"]["min_halves"]
    names = {"original": "first study", "numeric": "further tables",
             "mixed_E2oh": "all columns, standardised",
             "mixed_E2roh": "all columns, normal scores"}
    for o in r["outcomes"]:
        if o["group"] != last:
            if last is not None:
                rows.append("\\addlinespace")
            rows.append(f"\\multicolumn{{10}}{{l}}{{\\emph{{{names[o['group']]}}}}} \\\\")
            last = o["group"]
        tail = tails[o["cell"]]
        assert tail["flagged_all"] == o["tail_flagged"]       # the diagnostic of the protocol
        mark = ("T" if tail["flagged_numeric"] else "R" if tail["flagged_all"] else "")
        assert mark != "R" or tail["rare_categories"] > 0
        few, d, e = o["half_evaluations"] < least, o["decomposition"], o["power_error"]
        few_m = d["near_half_evaluations"] < least
        rows.append(" & ".join([
            f"\\texttt{{{o['cell']}}}", mark,
            str(o["half_evaluations"]),
            "---" if few else f2(o["predicted"]), "---" if few else f2(o["observed"]),
            f2(o["sd_obs_over_pred_median"]), f3(e["pilot_T1"]),
            str(d["near_half_evaluations"]), "---" if few_m else f2(d["near_observed"]),
            f3(e["potentials_10"])]) + " \\\\")
    head = (" & & \\multicolumn{5}{c}{pilot on real data} & \\multicolumn{3}{c}{pilot on the models} \\\\\n"
            "\\cmidrule(lr){3-7}\\cmidrule(lr){8-10}\n"
            "cell & tails & near & predicted & observed & spread & error & near & observed & error \\\\")
    return "\n".join(["\\begin{tabular}{lccccccccc}", "\\toprule", head, "\\midrule"]
                     + rows + ["\\bottomrule", "\\end{tabular}"])


def more_section():
    """The second study of trained generators (Section 8.3, Appendix B.9)."""
    r = load("trained_generators_more.json")
    P, O = r["protocol"], r["outcomes"]
    new = [o for o in O if o["group"] != "original"]
    cells = {o["cell"]: o for o in O}
    assert len(cells) == len(O)
    by = {v: [o for o in new if o["verdict"] == v]
          for v in ("calibrated", "low", "high", "undecided")}
    assert not by["high"]                                     # "optimistic" or undecided
    unfl = [o for o in new if not o["tail_flagged"]]
    assert sorted(o["verdict"] for o in unfl) == ["low", "undecided"]
    roh = [o for o in new if o["group"] == "mixed_E2roh"]
    roh_dec = [o for o in roh if o["verdict"] != "undecided"]
    assert all(o["verdict"] == "low" for o in roh_dec)
    proxy = [o["decomposition"]["proxy"] for o in O]
    extra = [o["decomposition"]["extrapolation"] for o in O]
    dec = [o for o in O if o["decomposition"]["near_half_evaluations"] >= P["min_halves"]]
    obs = {o["cell"]: o["decomposition"]["near_observed"] for o in dec}
    bad = min(obs, key=obs.get)
    ok = {c: v for c, v in obs.items() if c != bad}
    assert bad == "electricity:E1" and min(ok.values()) >= 0.70
    # the pilot on the trained models near its own threshold, the second study
    # apart from the first
    sec = {o["cell"]: o["decomposition"] for o in new
           if o["decomposition"]["near_half_evaluations"] >= P["min_halves"]}
    band = [d["near_observed"] for d in sec.values() if 0.70 <= d["near_observed"] <= 0.90]
    above = [c for c, d in sec.items() if d["near_observed"] > 0.90]
    assert above == ["electricity:E2roh"] and len(sec) - len(band) == 2
    first = [o["decomposition"]["near_observed"] for o in O if o["group"] == "original"
             and o["decomposition"]["near_half_evaluations"] >= P["min_halves"]]
    assert len(first) == 2
    C = r["C_second_stage"]
    e = C["mean_abs_power_error"]
    assert C["confirmed"]
    flips = {o["cell"]: o["sign_flips"] for o in O}
    assert {c for c, v in flips.items() if v} == {"electricity:E1", "electricity:E2oh"}
    train = {(c, g): v["train_over_sampling"] for grp in r["groups"].values()
             for c, x in grp["cells"].items() for g, v in x["classes"].items()}
    (tc, tg) = max(train, key=train.get)
    assert tg == "vae" and tc == "census-income:E2roh"
    shown = [c["cell"] for c in load("rows_needed.json")["rows"] if c["cell"] in cells
             and (c["cell"] in load("benchmark_floor_laws.json")["summary"]["qualifying"]
                  or c["cell"] in ("adult:E1", "census-income:E1"))]
    prox_shown = [cells[c]["decomposition"]["proxy"] for c in shown]
    n, k = len(P["n_grid"]), len({(m["gen"], m["seed"]) for m in r["training"]})
    old = load("trained_generators.json")["protocol"]
    units = sum(o["group"] == "numeric" for o in O) + len(P["levels"])
    c13 = len(new)
    solves = c13 * n * (2 * 2 * 40 + k * 10 + k * P["replicates"]) + c13 * k * 100
    numeric = [o for o in O if o["group"] in ("original", "numeric")]
    tables = {o["cell"].split(":")[0] for o in O}
    return {
        "table_more": more_table(),
        "more_n_cells": str(c13), "more_all": str(len(O)),
        "more_n_numeric": word(sum(o["group"] == "numeric" for o in O)),
        "more_n_mixed": word(len(P["levels"])),
        "more_n_mix_cells": word(sum(o["group"].startswith("mixed") for o in O)),
        "more_num_total": word(len(numeric)), "more_tables": word(len(tables)),
        "more_grid": ", ".join(thousands(x) for x in P["n_grid"]),
        "more_top": thousands(max(P["n_grid"])),
        "more_min_halves": str(P["min_halves"]),
        "more_cal": word(len(by["calibrated"])), "more_low": word(len(by["low"])),
        "more_und": word(len(by["undecided"])), "more_unfl": word(len(unfl)),
        "more_roh_low": word(len(roh_dec)),
        "more_roh_span": span([o["observed"] for o in roh_dec], f2),
        "more_size": pct1_span([o["size_identical"] for o in new]),
        "more_proxy_lo": f2(min(proxy)), "more_proxy_hi": f1(max(proxy)),
        "more_extra": span(extra, f2),
        "more_extra_pct": f"{int(np.ceil(100 * max(abs(x - 1) for x in extra)))}\\%",
        "more_err_pilot": f3(e["pilot_T1"]), "more_err_ten": f3(e["potentials_10"]),
        "more_err_drop": pct0(1 - e["potentials_10"] / e["pilot_T1"]),
        "more_better": str(len(C["cells_improved"])),
        "pm_dec": word(len(sec)), "pm_cal": word(len(band)), "pm_span": span(band, f2),
        "pm_high": f2(sec["electricity:E2roh"]["near_observed"]),
        "pm_first": " and ".join(f2(x) for x in first),
        "more_dec_bad": bad, "more_dec_bad_val": f2(obs[bad]),
        "more_elec_share": pct0(cells["electricity:E1"]["top_share"]),
        "more_flips": str(sum(flips.values())),
        "more_noflip": str(sum(v == 0 for v in flips.values())),
        "more_train_cell": tc, "more_train_max": f1(train[tc, tg]),
        "more_rows_n": word(len(shown)), "more_rows_proxy": span(prox_shown, f2),
        "more_models": str(k * (units + len(old["cells"]))),
        "more_solves": thousands(int(round(solves, -3))),
    }


def _sig2(x):
    """Two significant digits, as an integer with thin spaces."""
    e = int(np.floor(np.log10(x))) - 1
    return thousands(int(round(x / 10 ** e) * 10 ** e)) if e > 0 else str(int(round(x)))


def rows_needed_section():
    """Rows, training runs and multiplicity (Sections 5.2, 7.3, 8.2)."""
    r = load("rows_needed.json")
    bench = load("benchmark_floor_laws.json")["summary"]
    src = load("benchmark_sources.json")["sources"]
    qual = set(bench["qualifying"])
    cells = {c["cell"]: c for c in r["rows"]}
    assert qual <= {c for c, v in cells.items() if v["defined"]}
    trained = load("trained_generators.json")["protocol"]["cells"]
    extra = [c for c in trained if c not in qual]
    assert set(extra) == {"adult:E1", "census-income:E1"}
    n_lo = min(load("resolution_atlas.json")["n_grid"])
    shown = [c for c in cells if c in qual] + extra

    def fmt(x):
        return f"$<{n_lo}$" if x < n_lo else _sig2(x)

    rows = [[f"\\texttt{{{c}}}"] + [fmt(cells[c]["rows"][f]) for f in ("0.5", "0.25", "0.1")]
            + [thousands(src[c.split(":")[0]]["complete_rows"]), f1(cells[c]["size_spread"])]
            for c in shown]
    k = len(shown) - len(extra)
    body = [" & ".join(x) + " \\\\" for x in rows]
    table = "\n".join(["\\begin{tabular}{lrrrrr}", "\\toprule",
                       "cell & $50\\%$ & $25\\%$ & $10\\%$ & rows of the table & spread \\\\",
                       "\\midrule"] + body[:k] + ["\\midrule"] + body[k:]
                      + ["\\bottomrule", "\\end{tabular}"])
    q10 = [cells[c]["rows"]["0.1"] for c in qual]
    q25 = [cells[c]["rows"]["0.25"] for c in qual]
    assert min(q25) < n_lo <= min(q10)
    assert cells["adult:E1"]["rows"]["0.1"] > src["adult"]["complete_rows"]
    chk = [cells[c]["check_4000"] for c in shown if "check_4000" in cells[c]]
    assert max(chk) < 1                                       # "err on the safe side"
    runs = r["runs"]
    rest = sorted((x for x in runs if not x["resolved_by_single_runs"]), key=lambda x: x["runs"])
    last, mid = rest[-1], rest[:-1]
    assert last["cell"] == "adult:E1" and set(last["classes"]) == {"copula", "gmm"}
    assert last["runs"] > 900 > 10 * max(x["runs"] for x in mid)
    mult = {p["generators"]: p["rows_factor"] for p in r["pairs"]}
    return {
        "table_rows": table, "rn_n_lo": str(n_lo),
        "rn_q25_hi": _sig2(max(q25)), "rn_q10_lo": _sig2(min(q10)), "rn_q10_hi": _sig2(max(q10)),
        "rn_adult_rank": _sig2(cells["adult:E1r"]["rows"]["0.1"]),
        "rn_adult_raw": _sig2(cells["adult:E1"]["rows"]["0.1"]),
        "rn_adult_rows": thousands(src["adult"]["complete_rows"]),
        "rn_spread_max": f1(max(cells[c]["size_spread"] for c in shown)),
        "rn_check": span(chk, f2),
        "rn_mult4": f2(mult[4]), "rn_mult10": f2(mult[10]),
        "rn_run_pairs": str(len(runs)), "rn_run_single": word(len(runs) - len(rest)),
        "rn_run_mid": word(len(mid)),
        "rn_run_range": f"{int(np.ceil(mid[0]['runs']))} to {int(np.ceil(mid[-1]['runs']))}",
        "rn_run_inf": word(int(np.ceil(max(x["runs_unlimited_rows"] for x in mid)))),
        "rn_run_max_floor": "900",
        "n_qualifying_word": word(len(qual)),
    }


# --------------------------------------------------------------------------
# release 5.3.0: what the diagnostics leave open

def gap_section():
    """The projected gap against the true one (Section 3.5)."""
    C = {c["case"]: c for c in load("debiasing_known_truth.json")["cases"]}

    def proj(case):
        R = {x["n"]: x for x in C[case]["rows"]}
        out = []
        for n in (1000, 2000, 4000):
            a, b = R[n // 4], R[n]
            k = b["correction"] / (a["correction"] - b["correction"])
            out.append((k * (b["theta_minus_w2"] - a["theta_minus_w2"]), -b["theta_minus_w2"],
                        k * np.hypot(a["theta_minus_w2_se"], b["theta_minus_w2_se"])))
        return np.array(out)
    low, dil = proj("low rank"), proj("dilation")
    ind = np.vstack([proj("independent"), proj("reverse")])
    w2 = C["independent"]["w2sq"]
    assert abs(1 / (4 ** (2 / 8) - 1) - 2.4) < 0.05
    lr = {x["n"]: C["low rank"]["w2sq"] + x["theta_minus_w2"] for x in C["low rank"]["rows"]}
    assert C["low rank"]["w2sq"] == 8.0 and lr[250] < 7.5 < lr[4000]
    return {"or_lo": f2(lr[250]), "or_hi": f2(lr[4000]), "pg_plane": pct_span(low[:, 0] / low[:, 1]),
            "pg_full_gap": pct1(ind[:, 1].max() / w2),
            "pg_full_err": pct1(np.abs(ind[:, 0] - ind[:, 1]).max() / w2),
            "pg_dil": f1((np.abs(dil[:, 0]) / dil[:, 2]).max()),
            "pg_factor": "2.4"}


def null_quantile_section():
    """Normal quantiles for the null law (Section 4.2, Appendix B.4)."""
    r = load("null_quantiles.json")
    R = r["rows"]
    sk = {w: [x["skewness"] for x in R if x["law"] == w] for w in {x["law"] for x in R}}
    assert max(sk, key=lambda w: max(sk[w])) == "cube1"
    return {"nq_reps": thousands(r["replicates"]),
            "nq_skew": f"{f2(min(x['skewness'] for x in R))} to {f2(max(x['skewness'] for x in R))}",
            "nq_level": pct1_span([x["level_normal"] for x in R]),
            "nq_power": span([x["power_normal"] for x in R], f2),
            "nq_skew_1": span(sk["cube1"], f1),
            "nq_skew_5": f1(max(max(sk[w]) for w in ("cube5", "cube8", "gauss5"))),
            "nq_cant": pct1(max(x["level_cantelli"] for x in R))}


def budget_section():
    """19 against 199 permutations (Appendix B.6)."""
    R = load("permutation_budget.json")["rows"]
    st = {(x["name"], x["value"]): x["power"]["w2sq"] for x in load("statistic_comparison.json")["rows"]
          if x["kind"] == "synthetic"}
    assert all(abs(st[x["family"], x["factor"]] - x["power_19"]) < 1e-12 for x in R)
    d = [x["power_199"] - x["power_19"] for x in R]
    assert len(R) == 7 and [x["family"] for x in R].count("null") == 1
    t1 = next(x for x in R if x["family"] == "translation" and x["factor"] == 1.0)
    return {"pb_diff": f"${f2(min(d))}$ to $+{f2(max(d))}$", "pb_t1": f2(t1["power_199"])}


def decomposition_section():
    """Power near the threshold, the error of the correction and the projected
    gap on the trained generators (Sections 5.1, 5.2, 8.3, Appendix B.9)."""
    C = load("power_decomposition.json")["cells"]
    by = {c["cell"]: c for c in C}
    near = {c["cell"]: c["near"] for c in C if "near" in c}
    names = {o["cell"]: o for o in load("trained_generators_more.json")["outcomes"]}
    for c in C:                                      # the columns of Table 7
        assert abs(c["spread_cell_median"] - names[c["cell"]]["sd_obs_over_pred_median"]) < 1e-9
        assert c["near_half_evaluations"] == names[c["cell"]]["half_evaluations"]
        if "near" in c:
            assert abs(c["near"]["power_observed"] - names[c["cell"]]["observed"]) < 1e-9
    rows = [" & ".join([f"\\texttt{{{t}}}", f2(by[t]["spread_cell_median"]), f2(n["spread_median"]),
                        f"{f2(n['spread_q10'])}--{f2(n['spread_q90'])}", f2(n["se_over_sd_median"]),
                        f2(n["power_predicted"]), f2(n["power_pair_spread"]),
                        f2(n["power_per_study"]), f2(n["power_observed"])]) + " \\\\"
            for t, n in near.items()]
    head = (" & \\multicolumn{3}{c}{spread / predicted} & s.e.\\ / & \\multicolumn{4}{c}{power} \\\\\n"
            "\\cmidrule(lr){2-4}\\cmidrule(lr){6-9}\n"
            "cell & all pairs & near & deciles & spread & predicted & own spread & own s.e. & observed")
    table = "\n".join(["\\begin{table}[htbp]", "\\centering\\footnotesize",
                       "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{lcccccccc}",
                       "\\toprule", head + " \\\\", "\\midrule"] + rows
                      + ["\\bottomrule", "\\end{tabular}",
                         "\\caption{The power near the threshold, by cell with at least 20 such "
                         "half-evaluations: the",
                         "observed over the predicted spread, in median over all pairs, and in median and",
                         "deciles over the half-evaluations near the threshold; for these, the median "
                         "ratio of the",
                         "per-study standard error to the observed spread, and the mean power, predicted "
                         "from the",
                         "pilot, with the observed spread of the pair, with its per-study standard error "
                         "as well, and",
                         "observed.}", "\\label{tab:decomposition}", "\\end{table}"])
    mb, bk, ad = near["MiniBooNE:E1"], near["bank-marketing:E2roh"], near["adult:E2roh"]
    el = ("electricity:E1", "electricity:E2oh")
    corr = {c["cell"]: c["correction"] for c in C}
    med = [k["se_over_per_study_median"] for k in corr.values()]
    top = {t: k["se_over_per_study_max"] for t, k in corr.items()}
    assert set(sorted(top, key=top.get)[-2:]) == set(el)
    moved = {t: abs(n["power_observed_with_correction"] - n["power_observed"]) for t, n in near.items()}
    assert min(moved[t] for t in el) > 0.1 > max(v for t, v in moved.items() if t not in el)
    G = {c["cell"]: c["gap"] for c in C}
    dec = {t: g for t, g in G.items() if g["declared"]}
    full = [t for t, g in dec.items() if g["declared_exceeding_gap"] == g["declared"]]
    part = [g["declared_exceeding_gap"] / g["declared"] for t, g in dec.items() if t not in full]
    assert {"letter:E1", "census-income:E1", "adult:E1"} <= set(full)
    ratio = [o["decomposition"]["proxy"] for o in names.values()]
    rest = {t: abs(n["power_observed"] - n["power_per_study"]) for t, n in near.items()}
    plain = [t for t in near if t not in el]
    assert min(rest[t] for t in el) > 0.4 > 2 * max(rest[t] for t in plain)
    steps = {c["cell"]: c["steps"] for c in C if "steps" in c}
    assert len(steps) == 3
    pot = load("potential_choice.json")["rows"]

    big = {x["cell"]: x["by_n"]["2000"]["max"] for x in pot}
    wild = {"electricity:E1", "electricity:E2oh", "shuttle:E1"}
    plain_pc = [c for c in big if c == "letter:E1" or c.endswith(":E2roh")]
    mid_pc = [c for c in big if c not in wild and c not in plain_pc]
    assert len(plain_pc) == 5 and len(mid_pc) == 8
    assert max(big[c] for c in plain_pc) < 1.15 < max(big[c] for c in mid_pc) < 2 < min(
        big[c] for c in wild)
    assert all(names[c]["tail_flagged"] for c in wild)

    def pc(n, k):
        return [x["by_n"][str(n)][k] - 1 for x in pot]
    return {
        "table_decomposition": table,
        "rs_ok": f2(max(rest[t] for t in plain)), "rs_n": word(len(plain)),
        "rs_proxy": f2(max(abs(near[t]["power_pair_spread"] - near[t]["power_predicted"])
                           for t in plain)),
        "rs_caut": f2(max(abs(near[t]["power_per_study"] - near[t]["power_pair_spread"])
                          for t in plain)),
        "st_letter": span(list(steps["letter:E1"]["rise_over_mdd_by_class"].values()), f2),
        "st_pair": span([x["pair_change_over_mdd_median"] for x in steps.values()], f2),
        "st_max": f2(max(x["pair_change_over_mdd_max"] for x in steps.values())),
        "pc_med": pct1_span(pc(2000, "median")), "pc_plain": pct0(max(big[c] for c in plain_pc) - 1),
        "pc_mid": pct0(max(big[c] for c in mid_pc) - 1),
        "pc_wild": _list_words([f1(big[c]) for c in ("electricity:E1", "electricity:E2oh", "shuttle:E1")]),
        "pc_n500": pct1_span(pc(500, "median")), "pc_n1000": pct1_span(pc(1000, "median")),
        "pl_rows": span([c["pilot"]["rows_largest_over_median"] for c in C], f1),
        "dc_mb_near": f2(mb["spread_median"]), "dc_mb_cell": f2(by["MiniBooNE:E1"]["spread_cell_median"]),
        "dc_mb_pred": f2(mb["power_predicted"]), "dc_mb_pair": f2(mb["power_pair_spread"]),
        "dc_se": span([n["se_over_sd_median"] for n in near.values()], f2),
        "dc_bk_pair": f2(bk["power_pair_spread"]), "dc_bk_se": f2(bk["power_per_study"]),
        "dc_bk_obs": f2(bk["power_observed"]),
        "dc_ad_pair": f2(ad["power_pair_spread"]), "dc_ad_se": f2(ad["power_per_study"]),
        "dc_ad_obs": f2(ad["power_observed"]),
        "sc_med": span(med, f2), "sc_raise": pct1(np.sqrt(1 + max(med) ** 2) - 1),
        "sc_max": f1(max(top.values())),
        **{f"sc_e{i + 1}": f"{f2(near[t]['power_observed'])} to "
                            f"{f2(near[t]['power_observed_with_correction'])}"
           for i, t in enumerate(el)},
        "sc_else": f2(max(v for t, v in moved.items() if t not in el)),
        "gp_med": span([g["pair_gap_over_mdd_median"] for g in G.values()], f2),
        "gp_dec_cells": str(len(dec)), "gp_full_cells": word(len(full)),
        "gp_part": pct_span(part),
        "rw_lo": _sig2(1 / min(ratio) ** 2), "rw_hi": _sig2(max(ratio) ** 2),
    }


def split_text(R, cells):
    """The outcome in words; the assertions are its claims."""
    t = {g: [R[c, g].get("total_over_seed") for c in cells] for g in GEN_NAMES}
    assert max(t["vae"]) < 1.1 and min(t["gmm"]) > 1.3
    lo = [R[c, "gmm"]["total_over_seed_ci90"][0] for c in cells]
    cop = [R[c, "copula"]["training_over_sampling"] for c in cells]
    return ("the training rows\nadded little for the autoencoder, for which the variance of training on "
            f"new\nrows was {span(t['vae'], f1)} times that of the seed alone, and more for the "
            f"mixture,\nwith {f1(t['gmm'][0])} and {f1(t['gmm'][1])} times (lower ends of the $90\\%$ intervals "
            f"{f1(lo[0])} and {f1(lo[1])}).\nThe copula, which has no seed, moved between splits by "
            f"{span(cop, f2)} times the\nsampling variance.")


def pools_text(R, names, ns):
    """The outcome in words; the assertions are its claims."""
    def cov(k, laws):
        return [R[w, n][k]["coverage"] for w in laws for n in ns]
    g, atoms = ("gaussian_d4", "gaussian_d6"), ("discrete_4x5", "mixed_3b3g")
    infl = [R[w, n]["shared"]["sd_over_stated"] for w in g for n in ns]
    gap = max(abs(a - b) for a, b in zip(cov("shared", atoms), cov("independent", atoms)))
    assert max(cov("shared", g)) < min(cov("independent", g)) and min(infl) > 1.9 and gap < 0.1
    assert max(cov("shared", ["t3_d6"])) < 0.3
    return (f"With independent samples\nit covered in {pct_span(cov('independent', names))} of trials, "
            "below its level where the floors bend.\nWith one pool it covered in "
            f"{pct_span(cov('shared', g))} on the two Gaussian laws, whose\nprescriptions varied between "
            f"pools {span(infl, f1)} times as much as the fits state over the three\ntargets "
            "(the table gives the first), and in\n"
            f"{pct_span(cov('shared', ['t3_d6']))} on the heavy-tailed law; on the discrete and the mixed law "
            f"it stayed\nwithin {f2(gap)} of the independent samples. The interval describes the Monte Carlo\n"
            "error given the pool, and on continuous data that is the smaller part of its error.")


def split_section():
    """Training rows resampled (Section 8.2, Appendix B.8)."""
    a = load("training_split.json")
    R = {(x["cell"], x["gen"]): x for x in a["rows"]}
    cells = list(dict.fromkeys(x["cell"] for x in a["rows"]))
    assert (a["splits"], a["seeds"], a["n"], a["replicates"]) == (10, 2, 1000, 40)

    def ci(x):
        if "total_over_seed" not in x:
            return "---", "---"
        lo, hi = x["total_over_seed_ci90"]
        top = f1(hi) if np.isfinite(hi) and hi < 1000 else "$\\infty$"
        return f1(x["total_over_seed"]), f"[{f1(lo)}, {top}]"
    body = []
    for c in cells:
        for i, g in enumerate(GEN_NAMES):
            x = R[c, g]
            body.append(" & ".join([f"\\texttt{{{c}}}" if i == 0 else "", GEN_NAMES[g],
                                    f2(x["var_split"] / x["var_sampling"]),
                                    "---" if g == "copula" else f2(x["seed_over_sampling"]),
                                    f2(x["training_over_sampling"]), *ci(x)]) + " \\\\")
    table = "\n".join(["\\begin{table}[htbp]", "\\centering\\small",
                       "\\begin{tabular}{llccccc}", "\\toprule",
                       " & & \\multicolumn{3}{c}{over the sampling variance} & "
                       "\\multicolumn{2}{c}{both / seed} \\\\",
                       "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}",
                       "cell & generator & split & seed & both & ratio & $90\\%$ interval \\\\",
                       "\\midrule"] + body + ["\\bottomrule", "\\end{tabular}",
                       "\\caption{Training variance with the training rows resampled, at $n = 1\\,000$: "
                       "the variance of",
                       "the debiased distance between training splits, between the seeds of one split, and "
                       "their sum,",
                       "over the sampling variance of one evaluation; and the ratio of the sum to the "
                       "variance",
                       "between seeds, with its bootstrap interval over the splits (ten splits, two seeds "
                       "per split,",
                       "40 references).}", "\\label{tab:split}", "\\end{table}"])
    out = sorted({x["rows_outside"] for x in a["rows"]}, reverse=True)
    m = {x["cell"]: x for x in a["more_seeds"]}
    L, A = m["letter:E1"], m["adult:E1"]
    assert all(x["without_farthest"] < 0.5 * x["first_five"] for x in (L, A))
    assert A["ten_further"] < 0.25 * A["first_five"]
    return {"table_split": table, "sp_out": " and ".join(thousands(x) for x in out),
            "sp_text": split_text(R, cells),
            **{f"ms_{k}": f"{f2(L[q])} and {f2(A[q])}" for k, q in (
                ("five", "first_five"), ("without", "without_farthest"), ("ten", "ten_further"))}}


def sampler_section():
    """The sampler of the diffusion models (Section 8.2, Appendix B.8)."""
    a = load("sampler_variance.json")
    C, E = a["cells"], {x["s2"]: x for x in a["exact"]}
    assert a["max_rel_diff_to_study"] < 1e-8                  # the same random draws
    assert (a["n"], a["references"], a["floor_pairs"]) == (4000, 10, 5)
    names = [f"\\texttt{{{c}}}" for c in C]

    def by_cell(v, key, fmt):
        return _list_words([fmt(C[c]["variants"][v][key]) for c in C])

    def loss(s2, v):
        return 1 - E[s2][v]
    sc = {v: [C[c]["variants"][v]["scale_ratio"] for c in C] for v in a["variants"]}
    assert all(x < y < 1 for x, y in zip(sc["study"], sc["forward"]))
    assert all(x < y < 1 for x, y in zip(sc["study"], sc["all_steps"]))
    against = [(c, x) for c in C for x in C[c]["against"]]
    moved = [(c, x) for c, x in against if len(set(x["resolvable"].values())) > 1]
    turned = [(c, x) for c, x in against if not x["same_sign"]]
    assert not moved and all(not x["resolvable_in_study"] for _, x in turned)   # the text
    # the only orders that turn: the diffusion model overtakes both on adult:E1
    assert {(c, x["other"]) for c, x in turned} == {("adult:E1", "copula"), ("adult:E1", "gmm")}
    adult = C["adult:E1"]
    deb = {v: adult["variants"][v]["debiased"] for v in a["variants"]}
    rivals = [adult["classes"]["copula"], adult["classes"]["gmm"]]
    assert max(deb["forward"], deb["all_steps"]) < min(rivals) and max(rivals) < deb["study"]
    app = (
        "\\emph{The sampler of the diffusion model.} Of the two step variances of \\citet{ho2020}, that of "
        "the\nforward step is optimal for standard Gaussian data and the smaller one, of the forward "
        "posterior,\nfor data at a single point. Both studies take the smaller one, which loses spread "
        "whatever the\nnetwork has learned: for one Gaussian direction and the exact noise predictor, "
        f"{pct0(loss(1.0, 'study'))} of a\nunit variance and {pct0(loss(0.2, 'study'))} of a variance of "
        f"$0.2$ with {a['variants']['study']['steps']} steps, and "
        f"{pct1(loss(1.0, 'all_steps'))} and {pct1(loss(0.2, 'all_steps'))} with\nall "
        f"{thousands(a['variants']['all_steps']['steps'])}. We sampled the fifteen models again on the "
        f"random draws of the study. On\n{_list_words(names)} their\nmean scale ratios are "
        f"{by_cell('study', 'scale_ratio', f2)} in the study,\n"
        f"{by_cell('forward', 'scale_ratio', f2)} with the larger variance, and\n"
        f"{by_cell('all_steps', 'scale_ratio', f2)} with the smaller one and all steps; the debiased "
        f"distances at\n$n = 4\\,000$, over the first ten references, are\n"
        f"{by_cell('study', 'debiased', f2)};\n{by_cell('forward', 'debiased', f2)}; and\n"
        f"{by_cell('all_steps', 'debiased', f2)}. On\n\\texttt{{adult:E1}} "
        "either alternative turns the order of the diffusion model and both\nthe mixture and the "
        "copula, which single runs leave open; every comparison of classes that they\n"
        "resolve stays resolved, with the same sign.")
    text = (
        "Part of the diffusion model's\nloss is its sampler's and not the network's: with the larger "
        "of the two step variances the same models\nhave scale ratios of "
        f"{span(sc['forward'], f2)}, and on\n\\texttt{{adult:E1}} their distance falls from "
        f"{f2(deb['study'])} to {f2(deb['forward'])} on ten references, below those of\nthe mixture "
        "and the copula. No comparison of classes that single runs resolve depends on the\nchoice "
        "(\\cref{app:details-trained}).")
    return {"sv_app": app, "sv_text": text}


def pools_section():
    """The prescription interval when the sizes share a pool (Appendix C.7)."""
    a = load("prescription_pools.json")
    names = {"gaussian_d4": "Gaussian, $d = 4$", "gaussian_d6": "Gaussian, $d = 6$",
             "discrete_4x5": "four columns of five levels",
             "mixed_3b3g": "three binary, three Gaussian", "t3_d6": "Student-$t_3$, $d = 6$"}
    R, ns = {(x["law"], x["n"]): x for x in a["rows"]}, sorted({x["n"] for x in a["rows"]})
    assert ns == [2000, 4000, 8000]
    env = {(x["law"], x["n"]): x for x in load("envelope_pools.json")["rows"]}
    for key, x in R.items():
        assert abs(env[key]["shared"]["interval"] - x["shared"]["coverage"]) < 1e-12
    body = [" & ".join([names[w]]
                       + [f2(env[w, n]["shared"][q]) for q in ("interval", "envelope") for n in ns]
                       + [f2(R[w, n]["independent"]["coverage"]) for n in ns]
                       + [f2(R[w, ns[0]][k]["sd_over_stated"]) for k in ("shared", "independent")])
            + " \\\\" for w in names]
    head = (" & \\multicolumn{3}{c}{one pool, interval} & \\multicolumn{3}{c}{one pool, envelope} & "
            "\\multicolumn{3}{c}{independent, interval} & \\multicolumn{2}{c}{sd / stated} \\\\\n"
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(lr){11-12}\n"
            "law & " + " & ".join([thousands(n) for n in ns] * 3) + " & pool & indep. \\\\")
    table = "\n".join(["\\begin{table}[htbp]", "\\centering\\footnotesize",
                       "\\setlength{\\tabcolsep}{3.5pt}", "\\begin{tabular}{lccccccccccc}", "\\toprule",
                       head, "\\midrule"] + body + ["\\bottomrule", "\\end{tabular}",
                       "\\caption{Coverage of the calibrated $90\\%$ prescription interval for the "
                       "floors at",
                       "$n = 2\\,000$, the edge of the grid, $4\\,000$ and $8\\,000$, with every size "
                       "of the grid",
                       "re-split from one pool of 4\\,000 rows, alone and widened to the specification envelope, and "
                       "with independent",
                       "samples (Monte Carlo standard error at most 5\\%); and the standard deviation of the log "
                       "prescription for $2\\,000$",
                       "across trials over the one that the fits state.}",
                       "\\label{tab:pools}", "\\end{table}"])
    return {"table_pools": table, "pp_trials": str(a["trials"]), "pp_text": pools_text(R, names, ns)}


def envelope_section():
    """Coverage of the specification envelope under one pool (Appendix C.7)."""
    a = load("envelope_pools.json")
    R = [x for x in a["rows"] if x["law"] != "t3_d6"]
    T = [x for x in a["rows"] if x["law"] == "t3_d6"]
    G = [x for x in R if x["law"].startswith("gaussian")]
    assert len(R) == 12 and len(T) == 3 and a["trials"] == 100

    def v(rows, k, q):
        return [x[k][q] for x in rows]
    assert min(v(R, "shared", "envelope")) >= 0.96 and max(v(T, "shared", "envelope")) < 0.65
    assert min(v(a["rows"], "independent", "envelope")) >= 0.98
    assert all(x["shared"]["median_drift_50"] == 1.1 for x in G)
    return {"ep_text": (
        "This agrees with its misses on the benchmark cells (\\cref{app:law-beyond}), where the\n"
        "specification envelope covered every size but those of \\texttt{MiniBooNE:E1} beyond the grid.\n\n"
        "The severity threshold behind the envelope comes from errors given the pool as well, so that its "
        "coverage has to be\nmeasured. On the same pools the envelope covered in "
        f"{pct_span(v(R, 'shared', 'envelope'))} of trials on the four laws without heavy tails, with ends\n"
        f"{span(v(R, 'shared', 'width_envelope'), f2)} times apart in median, against "
        f"{span(v(R, 'shared', 'width_interval'), f2)} for the interval. On the two Gaussian laws the threshold "
        "was the\nsmallest value of its grid, 1.1, so the envelope is wider there than it need be. On the "
        f"heavy-tailed law it covered in only {pct_span(v(T, 'shared', 'envelope'))}\nof trials, and in "
        f"{pct_span(v(T, 'shared', 'envelope_admitted'))} of those whose profile the specification test admits, "
        f"although its ends lay {span(v(T, 'shared', 'width_envelope'), f1)} times\napart; with independent "
        f"samples it covered in {pct_span(v(T, 'independent', 'envelope'))}. A prescription should therefore be "
        "reported with the envelope,\nnot with the interval alone, and with neither where the tail diagnostic flags "
        "the data: the error is then that of the pool,\nand only further rows reduce it.")}


def pilot_laws_section():
    """The rows of the pilot on seven laws, with n at most N / 4 (Section 8.3,
    Appendix B.9)."""
    a = load("pilot_reuse_laws.json")
    R = {x["law"]: x for x in a["rows"]}
    assert list(R) == list(PILOT_LAWS)
    # the rows make no difference on any law, at two standard errors
    assert all(abs(x[f"{q}_reused_minus_disjoint"]) < 2 * x[f"{q}_difference_se"] + 1e-9
               for x in R.values() for q in ("level", "power"))
    gap = max(abs(x["level_reused_minus_disjoint"]) for x in R.values())
    bad = R["electricity:E1"]
    rest = [x for w, x in R.items() if w != "electricity:E1"]
    assert min(bad["level_reused"], bad["level_disjoint"]) > 0.2 > 0.08 > max(
        x["level_reused"] for x in rest)
    own = max(x["level_estimated"] - x["level_reused"] for x in R.values())
    assert own < 0.015
    text = (
        "The same\nholds with $n \\le N/4$ on seven laws, among them heavy tails, atoms, mixed columns and the "
        "encoded rows of three tables\n(\\cref{tab:pilotlaws}): with the pilot's rows and with separate ones the "
        f"level differed by at most {f1(100 * gap)} percentage points,\nwithin two standard errors on every law, and "
        "so did the power. Nor did the level rise by more when the size was set for the difference\nthat the pilot had measured "
        "instead of one fixed in advance. On \\texttt{electricity:E1} the test rejected a true null in "
        f"{pct0(bad['level_reused'])}\nof trials with the pilot's rows and in {pct0(bad['level_disjoint'])} with "
        "others: there it is the test that fails, and not the pilot\n(\\cref{sec:compare-variance}).")
    app = (
        "\\emph{Seven laws.} The same was done on the laws of \\cref{tab:pilotlaws} with $n \\le N/4$. A row of a "
        "table is a draw from its\n16\\,000 encoded rows, so that the truth is known there as well. The generators "
        "translate the law along the diagonal and contract\nit, both at $\\Wtwo^2 = 0.05$ of the total variance, or "
        "the first at $0.05$ of it plus $\\Delta$, where $\\Delta$ is the difference that\n500 rows detect with power "
        "$0.80$ given the spread at 500 over 2\\,000 replicates. The floors are means over 4\\,000 pairs. In the "
        "column\n``own target'' the size is that for the absolute mean difference over the ten references of the pilot, "
        "which under a true null\nis small and asks for the largest size allowed.")
    return {"pw_text": text, "pw_app": app, "table_pilotlaws": pilot_laws_table(),
            "pw_step": "with $\\Delta$ fixed in advance"}


def tail_level_section():
    """The level of the paired test under heavy tails (Section 5.2)."""
    a = load("level_heavy_tails.json")
    R = {(x["law"], x["n"]): x for x in a["rows"]}

    def lev(w):
        return [R[w, n]["level"] for n in (250, 1000)]
    E, M = lev("electricity:E1"), lev("MiniBooNE:E1")
    assert min(E) > 0.15 and M[0] > 0.15 > 0.06 > M[1]
    side = [R[w, n]["level_high_side"] for w in ("electricity:E1",) for n in (250, 1000)]
    assert max(side) < 0.005
    assert all(abs(R["electricity:E1", n]["mean_over_se"])
               < 2.6 * R["electricity:E1", n]["mean_mc_se_over_se"] for n in (250, 1000))
    ranks = lev("electricity:E1r") + lev("MiniBooNE:E1r")
    assert max(ranks) < 0.06
    return {"lt_text": (
        "The test needs them no less than the rule. Between a translation and a contraction of the\nrows of "
        "\\texttt{electricity:E1}, equally far from them, it rejected at the nominal $5\\%$ in "
        f"{pct0(E[0])} of {thousands(a['trials'])} trials at $n = 250$ and in\n{pct0(E[1])} at 1\\,000, and always in "
        "one direction: most samples miss the few extreme rows that carry the mean of the\ndifference, and a standard "
        f"error computed from them does not know of these rows. On \\texttt{{MiniBooNE:E1}} it was {pct0(M[0])} and "
        f"{pct0(M[1])},\nand on the normal scores of the two tables {pct1_span(ranks)}. A comparison on a table that the "
        "diagnostic flags\nshould therefore be made, or repeated, in normal scores.")}


def split_large_section():
    """Training variance with new training rows at n = 4000 (Section 8.2, Appendix B.8)."""
    a = load("training_split_large.json")
    R = {(x["cell"], x["gen"]): x for x in a["rows"]}
    cells = ("census-income:E1", "adult:E1")
    small = {(x["cell"], x["gen"]): x for x in load("training_split.json")["rows"]}
    study = load("trained_generators.json")["cells"]
    assert (a["n"], a["replicates"], a["splits"], a["seeds"], a["self_pairs"]) == (4000, 20, 10, 2, 5)
    both = {g: [R[c, g]["training_over_sampling"] for c in cells] for g in ("gmm", "ddpm")}
    seed = {g: [study[c]["classes"][g]["4000"]["train_over_sampling"] for c in cells]
            for g in ("gmm", "ddpm")}
    low = [small[c, "ddpm"]["training_over_sampling"] for c in cells]
    assert all(R[c, "ddpm"]["var_split"] > 4 * R[c, "ddpm"]["var_seed"] for c in cells)
    assert all(x > 2 * y for g in both for x, y in zip(both[g], seed[g]))
    infl = []
    for c in cells:                       # one mixture against one diffusion model
        D = np.array(a["distances"][c])
        half = len(D) // 2
        v = np.mean([(D[i] - D[half + j]).var(ddof=1) for i in range(half) for j in range(half)])
        t = sum(R[c, g]["var_split"] + R[c, g]["var_seed"] for g in ("gmm", "ddpm"))
        infl.append(float(np.sqrt(1 + t / v)))
    ts = [small[c, "ddpm"]["total_over_seed"] for c in cells]

    def two(v, fmt=f2):
        return f"{fmt(v[0])} and {fmt(v[1])}"

    def ci(c, g):
        lo, hi = R[c, g]["training_over_sampling_ci90"]
        return f"[{f2(lo)}, {f2(hi)}]"
    drop = [1 - x["restored_over_observed"] for x in a["rows"]]
    text = (
        "For the diffusion model, whose seeds hardly\ndiffer, the split was most of it: the variance of training on "
        f"new rows was {two(ts, f1)} times that of the seed. At\n$n = 1\\,000$ this is still little, {two(low)} "
        "times the sampling variance. But the sampling variance falls with $n$ and the\ntraining variance does not. "
        "Measured on the same models at $n = 4\\,000$ (\\cref{app:details-trained}), training on new rows\ngave "
        f"{two(both['ddpm'])} times the sampling variance for the diffusion model, where the seeds of the study had "
        f"given {two(seed['ddpm'])},\nand {two(both['gmm'])} times for the mixture, against {two(seed['gmm'])}. For "
        "a comparison of these two classes by one run each, each on\nrows of its own, that inflates the minimum "
        f"detectable difference by factors of {two(infl)}. A study with one training split\nunderstates what training "
        "on new data adds, and with it the numbers of runs below.")
    app = (
        "\\emph{Training rows resampled, at $n = 4\\,000$.} The twenty mixtures and the twenty diffusion models of "
        "each table were\ncompared with the same 20 references of 4\\,000 pool rows, with the floors from five pairs of "
        "samples. Over the sampling variance,\nthe split and the seed gave "
        + "; ".join(
            f"{f2(R[c, g]['split_over_sampling'])} and {f2(R[c, g]['seed_over_sampling'])} for the {GEN_NAMES[g]}"
            f"{' model' if g == 'ddpm' else ''}\non \\texttt{{{c}}}" for c in cells for g in ("gmm", "ddpm"))
        + ". The $90\\%$ bootstrap intervals of their sums over the splits are, in the\nsame order, "
        + ", ".join(ci(c, g) for c in cells for g in ("gmm", "ddpm"))
        + f". With the loss of the finite pool\nrestored the ratios are {pct_span(drop)} lower.")
    return {"tl_text": text, "tl_app": app}


def pilot_section():
    """The rows of the pilot (Section 8.3, Appendix B.9)."""
    a = load("pilot_reuse.json")
    R = a["rows"]
    assert (a["d"], a["pool"], a["pilot_replicates"], a["w2sq"], a["delta"]) == (8, 4000, 10, 0.4, 0.24)
    assert [x["n0"] for x in R] == [100, 250, 500]
    over = [x["predicted_over_observed_spread_reused"] - 1 for x in R]
    assert over[0] > over[1] > over[2] > 0
    # reusing the rows costs neither level nor power beyond Monte Carlo error
    assert all(x["level_reused"] < 0.05 and abs(x["power_reused"] - x["power_disjoint"]) < 0.02
               for x in R)
    ideal = 1000 * (2.8015852 * a["sd_at_1000"] / a["delta"]) ** 2

    def sp(k):
        return pct1_span([x[k] for x in R])
    return {"pl_level_r": sp("level_reused"), "pl_level_d": sp("level_disjoint"),
            "pl_power_r": span([x["power_reused"] for x in R], f2),
            "pl_power_d": span([x["power_disjoint"] for x in R], f2),
            "pl_trials": thousands(a["trials"]),
            "pl_over": _list_words([pct0(x) for x in over]),
            "pl_n": _list_words([thousands(int(round(x["n_median_reused"]))) for x in R]),
            "pl_ideal": thousands(int(round(ideal, -1)))}


def review_text_section():
    """Protocol details and run counts (Sections 7.4 and 8.2, Appendices B.12, C.4)."""
    rows = load("variance_rule.json")["beyond"]["rows"]
    tails = {x["cell"]: x["flagged_numeric"] for x in load("tail_columns.json")["rows"]}
    ok = {r["table"] for r in rows if not tails[r["table"]]}
    assert ok == {"census-income:E1r", "MiniBooNE:E1r", "covertype:E1"}
    assert len({r["table"] for r in rows}) == 6
    q = "measured_over_predicted_8000"
    runs = sorted((x for x in load("rows_needed.json")["runs"] if not x["resolved_by_single_runs"]),
                  key=lambda x: x["runs"])[:-1]
    one = [x for x in load("rows_needed.json")["runs"] if not x["resolved_by_single_runs"]]
    assert all(x["runs_one_reference"] is None for x in one)
    pv = [r for r in load("prescription_validation.json")["rows"] if r["qualifies"]]
    laws = {r["dataset"]: r for r in load("benchmark_floor_laws.json")["records"]}

    def applies(t):                       # certgen.design, the regime of the calibration
        x = laws[t]
        med = [np.median(v) for v in x["replicates"].values()] if "replicates" in x else None
        cv = (np.median([np.std(v, ddof=1) / m for v, m in zip(x["replicates"].values(), med)])
              if med else np.nan)
        return 3.5 <= x["d_eff"] <= 7.0 and 0.02 <= cv <= 0.16
    cal = {r["dataset"] for r in pv if applies(r["dataset"])}
    return {"vr_ok": span([r[q] for r in rows if r["table"] in ok], f2),
            "vr_flag": span([r[q] for r in rows if r["table"] not in ok], f2),
            "rt_range": f"{min(x['runs_t'] for x in runs)} to {max(x['runs_t'] for x in runs)}",
            "rt_inf": word(max(x["runs_t_unlimited_rows"] for x in runs)),
            "or_none": word(len(one)),
            "cal_yes": word(len(cal)),
            "cal_level": f3(load("interval_coverage.json")["level_calibration"][
                "inverse_map_requested_to_nominal"]["0.9"])}


# --------------------------------------------------------------------------
# release 5.3.3: the third review

def tail_section():
    """The tail diagnostic with rare categories apart (Sections 5.2, 7.1, 8.3)."""
    a = load("tail_columns.json")
    T = {x["cell"]: x for x in a["rows"]}
    O = load("trained_generators_more.json")["outcomes"]
    S = a["summary"]
    dom = S["tail_dominated_by_indicators_only"]
    assert S["qualifying_changes"] == [] and sorted(dom) == [
        "adult:E2oh", "covertype:E1", "covertype:E1r"]
    new = [o for o in O if o["group"] != "original"]

    def tally(flag):
        v = [o["verdict"] for o in new if T[o["cell"]]["flagged_numeric"] == flag]
        return len(v), [v.count(k) for k in ("calibrated", "low", "undecided")]
    (n1, f), (n0, u) = tally(True), tally(False)
    only = S["flagged_by_indicators_only"]
    assert sorted(only) == ["adult:E2roh", "census-income:E2roh", "covertype:E1"]
    assert u == [1, 3, 1] and f == [3, 3, 2]                  # the text spells them out
    return {"tc_only": word(len(only)), "tc_dom": word(len(dom)), "tc_unfl": word(n0), "tc_fl": word(n1),
            "tc_u": f"{word(u[0])} is calibrated, {word(u[1])} are too optimistic and {word(u[2])} is "
                    "undecided",
            "tc_f": f"{word(f[0])}, {word(f[1])} and {word(f[2])}"}


def protocol_section():
    """Replicate counts, the noise of the floors and the finite pool (Section 8.2,
    Appendix B.8), and the order that the bracket guarantees (Section 5.1)."""
    r = load("trained_generators.json")
    P, more = r["protocol"], load("trained_generators_more.json")
    assert (P["pilot_replicates"], P["self_pairs"], P["replicates"], P["n0"]) == (40, 10, 40, 500)
    pool = load("benchmark_floor_laws.json")["records"][0]["n"]

    def restored(v, n):
        return v["var_train"] / (v["var_ref"] / (1 - n / pool) + v["var_err"])
    vae = [restored(r["cells"][c]["classes"]["vae"]["4000"], 4000) for c in ("letter:E1", "adult:E1")]
    seen = [r["cells"][c]["classes"]["vae"]["4000"]["train_over_sampling"]
            for c in ("letter:E1", "adult:E1")]
    big = max(((v["train_over_sampling"], restored(v, 2000)) for g in more["groups"].values()
               for c in g["cells"].values() for v in c["classes"].values()))
    assert f1(big[0]) == f1(big[1]) and all(a > b for a, b in zip(seen, vae))
    sure = total = 0
    for c in r["cells"].values():
        phi = c["design"]["4000"]["phi2_P"]
        m = [(x["gen"], x["by_n"]["4000"]["d2_mean"] ** 0.5, x["by_n"]["4000"]["phi2_Q"] ** 0.5)
             for x in c["models"]]
        for i, a in enumerate(m):
            for b in m[i + 1:]:
                if a[0] == b[0] == "copula":
                    continue
                total += 1
                sure += int(min(a[1], b[1]) < max((a, b), key=lambda x: x[1])[1] - phi ** 0.5
                            - max((a, b), key=lambda x: x[1])[2])
    assert sure == 0 and total == load("unbalanced_design.json")["stored_pairs"]
    return {"fp_vae": f"{f1(vae[0])} and {f1(vae[1])}", "fp_seen": f"{f1(seen[0])} and {f1(seen[1])}",
            "fp_top": f1(big[1]), "fp_share": f2(4000 / pool), "br_pairs": str(total)}


def cost_section():
    """What several generated rows per real row cost in time (Section 5.3)."""
    a = load("multiple_cost.json")
    assert a["k"] == 4 and f2(a["saving"]) == "1.71"
    r = [x["time_ratio"] for x in a["rows"]]
    return {"mc_side": f1(a["rows_per_side_ratio"]), "mc_mem": f1(a["memory_ratio"]),
            "mc_pred": span(a["predicted_time_ratio"], lambda x: rnd(x, 0)),
            "mc_obs": rnd(np.median(r), 0) if np.median(r) >= 9.5 else f1(np.median(r)),
            "mc_range": span([min(r), max(r)], f1)}


def law_bound_section():
    """The plan-pullback bound for the law of the decoder (Appendix D.3)."""
    a = load("plan_pullback_law.json")
    C, (k0, _, k1) = a["cells"], [str(k) for k in a["k"]]
    assert (k0, k1) == ("1", "4") and len(C) == 6
    b0, b1 = ([c["by_k"][k]["bound_over_best"] for c in C] for k in (k0, k1))
    assert all(x > y > 1 for x, y in zip(b0, b1))
    assert all(c["by_k"][k0]["exact"] > c["by_k"][k1]["exact"] for c in C)
    se = max(c["by_k"][k]["relative_se_of_squared_bound"] for c in C for k in (k0, k1))
    return {"ppl_text": (
        f"On the six autoencoders above, the averaged bound from {a['draws']} sets of draws was "
        f"{span(b0, f2)}\ntimes the best value that we have for the distance to the law, the exact "
        f"mean at $K = 4$, with $K = 1$, and\n{span(b1, f2)} times with $K = 4$; the standard error of "
        f"its square was at most {pct1(se)}.")}


def dual_section():
    """The standard error where potentials are not unique (Section 5.2)."""
    a = load("dual_uniqueness.json")
    R = a["rows"]
    many, one = [x for x in R if not x["unique_potentials"]], [x for x in R if x["unique_potentials"]]
    top = max(x["n"] for x in R)
    laws = list(dict.fromkeys(x["law"] for x in many))
    assert min(x["se_over_sd"] for x in many) > 1 and max(x["level"] for x in many) < 0.05
    ends = [x["median_ratio_of_ends"] for x in many if x["law"] != "lattice"]
    assert max(ends) < 1.005
    return {"du_text": (
        f"On {word(len(laws))} laws with finite support whose potentials are not unique the standard error was "
        f"{span([x['se_over_sd'] for x in many], f2)} times the spread\nin {thousands(a['trials'])} trials "
        f"at $n = 250$ and {thousands(top)}, and the test rejected in "
        f"{pct1_span([x['level'] for x in many])} at the nominal $5\\%$; on a law with unique\npotentials it "
        f"was {span([x['se_over_sd'] for x in one], f2)} times the spread, with "
        f"{pct1_span([x['level'] for x in one])}. The normal quantiles were a smaller matter: with the spread itself in "
        f"place of the\nstandard error they gave {pct1_span([x['normal_quantile_level'] for x in many])} on the "
        f"{word(len(laws))} laws. The caution has a price, since a size planned from such a standard\nerror can be "
        f"{rnd(max(x['se_over_sd'] for x in many) ** 2, 0)} times what is needed. Comparing the potentials at the two "
        "ends of the optimal set of one\nsample is no check of uniqueness: on three of the "
        f"{word(len(laws))} laws they gave almost the same standard error.")}


PILOT_LAWS = {"gaussian_d8": "Gaussian, $d = 8$", "t3_d6": "Student-$t_3$, $d = 6$",
              "discrete_4x5": "four columns of five levels",
              "mixed_3b3g": "three binary, three Gaussian",
              "electricity:E1": "\\texttt{electricity:E1}", "MiniBooNE:E1": "\\texttt{MiniBooNE:E1}",
              "adult:E2oh": "\\texttt{adult:E2oh}"}


def pilot_laws_table():
    """The study of the pilot's rows on seven laws (Appendix B.9)."""
    a = load("pilot_reuse_laws.json")
    assert (a["pool"], a["n0"], a["n_max"], a["trials_level"], a["trials_power"]) == (
        4000, 250, 1000, 2000, 1000)
    body = [" & ".join([PILOT_LAWS[x["law"]], thousands(int(round(x["n_median_power_reused"])))]
                       + [f3(x[f"level_{k}"]) for k in ("reused", "disjoint", "estimated")]
                       + [f2(x[f"power_{k}"]) for k in ("reused", "disjoint")]) + " \\\\"
            for x in a["rows"]]
    return "\n".join(
        ["\\begin{table}[htbp]", "\\centering\\small", "\\begin{tabular}{lcccccc}", "\\toprule",
         " & & \\multicolumn{3}{c}{level} & \\multicolumn{2}{c}{power} \\\\",
         "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}",
         "law & size & same rows & other rows & own target & same rows & other rows \\\\", "\\midrule"]
        + body + ["\\bottomrule", "\\end{tabular}",
                  "\\caption{A comparison sized by a pilot that shares its pool of real rows, by law: the median "
                  "size that",
                  "the pilot chose for the target fixed in advance; the rejection rate when the target is zero, at the nominal $5\\%$, with the "
                  "final reference",
                  "from the rows of the pilot, from other rows, and from the rows of the pilot with the size set for "
                  "the difference",
                  "that the pilot itself measured; and the power at the fixed target. Pools of 4\\,000 "
                  "rows, ten",
                  "references of 250 rows in the pilot, sizes up to 1\\,000; 2\\,000 trials for the level and "
                  "1\\,000 for the power.}", "\\label{tab:pilotlaws}", "\\end{table}"])


def copying_table():
    """The copying tests on the trained generators, by class (Appendix B.9)."""
    M = load("copying_trained.json")["models"]
    body = []
    for g, name in GEN_NAMES.items():
        v = [m for m in M if m["gen"] == g]
        r = [m["training"]["reading"] for m in v]
        h = [m["holdout"] for m in v]
        body.append(" & ".join(
            [name] + [str(r.count(k)) for k in ("no sign", "close, not copied", "undecided",
                                                "verbatim copies")]
            + [str(sum(m["unseen"]["p_value"] <= 0.05 for m in v)),
               span([x["share"] for x in h], f3), str(sum(x["p_value"] <= 0.05 for x in h)),
               pct1(max(x["copied_equivalent"] for x in h))]) + " \\\\")
    n = {sum(m["gen"] == g for m in M) for g in GEN_NAMES}
    assert n == {80}
    return "\n".join(
        ["\\begin{table}[htbp]", "\\centering\\small", "\\setlength{\\tabcolsep}{5pt}",
         "\\begin{tabular}{lcccccccc}", "\\toprule",
         " & \\multicolumn{4}{c}{reading on the training rows} & on unseen & "
         "\\multicolumn{3}{c}{against held-out rows} \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(lr){6-6}\\cmidrule(lr){7-9}",
         "class & no sign & close & undecided & copies & flagged & share & rejected & largest \\\\",
         "\\midrule"] + body
        + ["\\bottomrule", "\\end{tabular}",
           "\\caption{Copying from the training rows, by class of generator over the 16 cells: five models per "
           "class and cell,",
           "80 in all. The reading of \\cref{sec:tests-leakage} on the training rows (close: \\emph{close, not "
           "copied}); the models",
           "that the same test flags on as many rows that they never saw; the range of the share of generated rows "
           "that lie closer to",
           "a training row than to an unseen one, the models for which the exact test rejects an even split at "
           "$5\\%$, and the largest",
           "share of exact copies that would explain it.}", "\\label{tab:copying}", "\\end{table}"])


def copying_section():
    """The copying tests on the rows that the models were trained on (Section 8.3,
    Appendix B.9)."""
    a = load("copying_trained.json")
    M = a["models"]
    assert (a["n_train"], a["n_generated"], a["n_reading"]) == (4000, 4000, 1000)
    read = [m["training"]["reading"] for m in M]
    assert len(M) == 320 and "verbatim copies" not in read
    flag = [m for m in M if m["training"]["p_value"] <= 0.05]
    both = [m for m in flag if m["unseen"]["p_value"] <= 0.05]
    H = {g: [m["holdout"] for m in M if m["gen"] == g] for g in GEN_NAMES}
    rej = {g: sum(h["p_value"] <= 0.05 for h in v) for g, v in H.items()}
    top = {g: max(h["copied_equivalent"] for h in v) for g, v in H.items()}
    assert rej["copula"] < rej["vae"] < rej["gmm"] < rej["ddpm"] and rej["copula"] <= 8
    cen = [m["holdout"] for m in M if m["gen"] == "ddpm" and m["cell"].startswith("census-income:E2")]
    assert len(cen) == 10 and all(h["p_value"] <= 0.05 for h in cen)
    assert max(h["copied_equivalent"] for h in cen) == top["ddpm"]
    seen = max(m["training"]["overlap_gen"] for m in M)
    held = max(m["training"]["overlap_held"] for m in M)
    text = (
        "\\Cref{tab:copying} gives the copying tests on the rows that the models of both studies were "
        f"trained on,\n{len(M)} readings of the 240 models. None is \\emph{{verbatim copies}}: at most "
        f"{pct1(seen)} of the generated rows of a model\noccur in the half $A$ of its training rows, where up to "
        f"{pct1(held)} of the rows of the other half do. The rank test flagged {len(flag)} readings,\n{read.count('undecided')} of them "
        f"undecided, and {len(both)} of the {len(flag)} also on rows that the model never saw. The test against "
        "held-out rows says\nmore. The copula depends on its training rows no more than the level of the test "
        f"allows ({rej['copula']} rejections in 80), the\nautoencoder a little ({rej['vae']}), and the diffusion "
        f"model clearly ({rej['ddpm']}). On \\texttt{{census-income}} with its categorical\ncolumns "
        f"{span([100 * h['share'] for h in cen], lambda x: rnd(x, 0))}\\% of the rows of the diffusion model lay "
        f"closer to a training row than to an unseen one, as if up to {pct0(top['ddpm'])} of them\nwere exact "
        "copies, although hardly any is: the model fits its training rows more closely than their law. Every "
        "fitted\ngenerator depends on its rows to some extent, and with enough generated rows the test will "
        "reject; what matters is the\nsize of the excess.")
    app = (
        "\\emph{Copying.} Every model of the 16 cells supplied 4\\,000 rows. The rank test took the 4\\,000 "
        "training rows of the model,\nsplit into halves, and the first 1\\,000 generated rows. Its control put "
        "4\\,000 rows of the evaluation pool in the place of the\ntraining rows, and the exact test compared the "
        "training rows with these unseen ones. The mixed tables are read in both\nencodings, which share their "
        "models.")
    return {"ct_text": text, "ct_app": app, "table_copying": copying_table()}


def holdout_section():
    """The exact test against held-out rows (Section 4.4, Appendix B.5)."""
    a = load("copying_trained.json")["simulation"]
    R = {(x["law"], x["kind"], x["value"]): x for x in a["rows"]}
    laws = list(dict.fromkeys(x["law"] for x in a["rows"]))
    assert len(laws) == 4 and (a["n_train"], a["n_holdout"], a["n_generated"]) == (1500, 1500, 800)

    def rates(kinds, key):
        return [x[key] for x in a["rows"] if (x["kind"], x["value"]) in kinds]
    clean = [("fresh", 0.0), ("contracted", 0.9), ("contracted", 0.6), ("half", 0.5)]
    level = rates(clean, "holdout_rate")
    assert max(level) < 0.05 + 2.6 * np.sqrt(0.05 * 0.95 / a["trials"])
    half = rates([("perturbed", 0.5)], "holdout_rate")
    assert min(half) == 1.0
    cont = [R[w, "perturbed", 0.5]["leakage_rate"] for w in ("copula_d6", "corr_gaussian_d8")]
    assert max(cont) < 0.01
    ten, five = [("copies", 0.1)], [("copies", 0.05)]
    more = [("copies, 4000 rows", 0.05)]
    text = (
        f"In simulations (\\cref{{app:details-leakage}}) it rejected in {pct1_span(level)} of trials at the "
        "nominal\n$5\\%$ for generators that copy nothing, contracted or not, where the rank test flagged the "
        f"contracted\nones in {pct_span(rates(clean[1:], 'leakage_rate'))}. It found copies of 10\\% of the rows in "
        f"{pct_span(rates(ten, 'holdout_rate'))} of trials, against\n{pct_span(rates(ten, 'leakage_rate'))}, and "
        "in every trial copies perturbed by half of the median nearest-neighbour distance, which\nthe rank test "
        "misses on the continuous laws. Generated rows add power: with 4\\,000 in place of 800, copies of\n5\\% "
        f"were found in {pct_span(rates(more, 'holdout_rate'))} of trials instead of "
        f"{pct_span(rates(five, 'holdout_rate'))}.")
    app = (
        "\\emph{The test against held-out rows.} On four laws, the Gaussian copula, the correlated Gaussian, six "
        "columns of\nfive levels, and three columns of four levels beside three Gaussian ones, 1\\,500 rows are "
        "training rows and\n1\\,500 are held out, and the generator supplies 800 rows, in one scenario 4\\,000; "
        f"every rate is over {a['trials']} trials at level\n$0.05$ with 999 permutations. Generators that copy "
        "nothing draw fresh rows, contract them towards the mean by $0.9$ or by\n$0.6$, or contract half of them by "
        "one half; copies are of training rows. A generated row at the same distance from several\nreal rows counts "
        "for each in equal parts. The rank test, run beside it, splits the same training rows into halves and does "
        "not\nsee the held-out ones.")
    return {"ho_text": text, "ho_app": app}


SECTIONS = (tail_section, protocol_section, cost_section, law_bound_section, dual_section,
            holdout_section, copying_section, envelope_section, pilot_laws_section,
            tail_level_section, split_large_section, floor_section, knowntruth_section, centred_section, copula_section, stress_section, reporting_section, ppc_vae_section, ppc_cost_section, pv_section, leakage_section, regime_section, matching_section,
            tables_section, ot_section, statterm_section, level_section, calibration_section, detectability_section, variance_section,
            statistics_section, highdim_section,
            equivalence_section, spec_section, skill_section,
            spec_smooth_section, spec_tails_section, benchmark_section, wls_section,
            halffit_section, atlas_section,
            interval_section,
            trained_section, near_section, more_section, rows_needed_section, variance_bound_section, unequal_section,
            bounded_section, certify_section, formal_section,
            gap_section, null_quantile_section, budget_section, decomposition_section,
            split_section, sampler_section, pools_section, pilot_section, review_text_section)


def all_numbers() -> dict:
    """{key: formatted value} for every number the manuscript quotes."""
    out = {}
    for fn in SECTIONS:
        for k, v in fn().items():
            if k in out:
                raise KeyError(f"duplicate key {k}")
            out[k] = v
    return out


# Design parameters and conventions stated in the manuscript itself.
DESIGN_PARAMETERS = {
    "38": "exact assignment cost after y -> y^3 in the proof of Proposition 3 (App. A)",
    "50": "exact assignment cost after y -> y^3 in the proof of Proposition 3 (App. A)",
    "0.05": "significance level; latent mean shift (Appendix D.7); share of variance (App. B.7)", "0.80": "power", "0.90": "interval level",
    "0.975": "normal quantile index", "0.5": "margin in floors; distance ratio",
    "1.5": "margin in floors", "0.25": "squared ratio", "0.6": "correlation",
    "0.159": "1/(2 pi), cited constant", "0.2": "exponent",
    "4.0": "release 4.0.0, which added the Lean proofs", "5.2": "software version 5.2.0; version of an AI assistant named in the acknowledgments",
    "0.8": "correlation of the copula of the sliced exponents (App. B.6)",
    "64": "first grid point N/64",
    "512": "projections of sliced W2",
    "0.95": "threshold on R^2 of the floor-law fit",
    "95": "level of the Clopper-Pearson interval",
    "0.1": "standard deviation of the decoder biases (Appendix D.7)",
    "1.1": "scale of the second latent sample (Appendix D.7)",
    "0.81": "scale ratio below which the report warns (lambda = 0.9)",
    "0.9": "correlation of the laws of Table 1 (Section 3.5, App. B.2)",
    "5.5": "version of an AI assistant named in the acknowledgments",
    "5.6": "version of an AI assistant named in the acknowledgments",
    "5.3": "version of an AI assistant named in the acknowledgments",
    "2026": "year named in the acknowledgments",
    "199": "permutations of the larger budget (App. B.6)",
    "0.24": "target difference of the pilot study (App. B.9)",
    "7.5": "squared distance of a translation (Section 5.1)",
    "7.50": "squared distance of a translation (Section 5.1)",
    "5000": "ten times n0 = 500 (Section 8.3)",
    "1300": "training rows of the digits autoencoders (App. D.7)",
    "497": "held-out rows of the digits autoencoders (App. D.7)",
}

# Figures quoted from cited works, with the citation key.
CITED_FIGURES = {
    "3.2": "dufour2026", "75": "card2020", "2000": "card2020",
    "3.3": "delbarioloubes2019 (Theorem 3.3)",
}


if __name__ == "__main__":
    for k, v in all_numbers().items():
        print(f"{k:<28} {v}")
