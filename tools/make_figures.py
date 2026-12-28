"""Draw every figure of the manuscript from the artifacts in results/.

    python tools/make_figures.py                       # all of them
    python tools/make_figures.py fig_overview fig_unequal

Writes paper/figures/*.pdf and results/figures_manifest.json, which records
for every figure the sha256 of each artifact it is drawn from;
tests/test_manuscript.py fails when an artifact changes after its figure was
drawn.

Every figure is drawn at the text width of the manuscript (6.0 in) and
included at that width, so its type keeps the sizes set here: STIX, the
Times design of the text, and Computer Modern typewriter for the names of
tables, as in the text; numbers are grouped with thin spaces, as in the text.
Fonts are embedded as TrueType (Type 42). A colour keeps its meaning: blue is
the plug-in distance and the first of two encodings or steps, green the
corrected distance, grey the data law against itself; ordered magnitudes use
one sequential blue ramp, and the four classes of trained generators have
their own colours and markers. Every series also has its own marker or line
style, so no information is carried by colour alone. Dashed black lines are
reference values, shaded areas regions with a meaning stated in the figure or
its caption. In the overview (fig_overview) the measurements are to scale and
read from the artifacts; only the small plot of its second stage is schematic.

Before a figure is written, _audit checks its layout and fails on any
defect: a label that leaves the page or its panel, two labels that touch,
or a label or legend that touches a drawn line, marker, bar, band or arrow.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PathCollection  # noqa: E402
from matplotlib.legend import Legend  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.path import Path  # noqa: E402
from matplotlib.text import Annotation, Text  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "figures")
TEXTWIDTH = 6.0          # \textwidth of jmlr2e.sty, in inches
BLUE, ORANGE, AQUA, VIOLET, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#7d5ba6", "#8a8984"
GOLD = "#c48f1a"
INK, MUTED, SPINE, GRID, SHADE = "#1c1c1a", "#6b6a65", "#4d4c48", "#e6e5e1", "#efeee9"
SEQ = ["#b5d0f0", "#7fb0e6", "#4a8fdc", "#2a78d6", "#1b5aa8", "#123f78"]
TT = "cmtt10"            # Computer Modern typewriter, the \texttt of the text
MIN_PT = 6.5             # smallest type size allowed in a figure

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "figure.labelsize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.titlelocation": "left", "axes.titlepad": 4.0, "axes.labelpad": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": SPINE, "axes.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.color": SPINE, "ytick.color": SPINE, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
    "xtick.minor.width": 0.45, "ytick.minor.width": 0.45, "xtick.major.pad": 2.5,
    "ytick.major.pad": 2.5, "grid.color": GRID, "grid.linewidth": 0.5,
    "lines.linewidth": 1.2, "lines.markersize": 3.6, "lines.markeredgewidth": 0.8,
    "lines.solid_capstyle": "butt", "lines.dash_capstyle": "butt",
    "legend.frameon": False, "legend.handlelength": 2.0, "legend.handletextpad": 0.5,
    "legend.borderaxespad": 0.3, "legend.borderpad": 0.2, "legend.labelspacing": 0.35,
    "legend.columnspacing": 1.4,
    "figure.constrained_layout.w_pad": 2 / 72, "figure.constrained_layout.h_pad": 2 / 72,
    "figure.constrained_layout.wspace": 0.03, "figure.constrained_layout.hspace": 0.03,
    "savefig.bbox": None, "savefig.pad_inches": 0.0,
})


def _load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None, None
    with open(p, "rb") as fh:
        raw = fh.read()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _num(v):
    """An integer in math mode as the text sets it: thin space between groups of three."""
    return f"{int(v):,}".replace(",", r"\,")


def _n(v):
    return f"${_num(v)}$"


class _Warnings(logging.Handler):
    """Collects what matplotlib logs while a figure is drawn (a glyph missing from a font)."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


_LOG = _Warnings()
logging.getLogger("matplotlib").addHandler(_LOG)


def _freeze(fig):
    """Run the layout once and keep it, so that artists placed from it stay placed."""
    fig.canvas.draw()
    fig.set_layout_engine("none")
    return fig.canvas.get_renderer()


def _row_xlabel(fig, axes, text):
    """One x label for a row of panels, centred under the row at the distance
    an axis label keeps from its tick labels."""
    axes[0].set_xlabel(text)
    _freeze(fig)
    a, b = axes[0].get_position(), axes[-1].get_position()
    axes[0].xaxis.label.set_x((0.5 * (a.x0 + b.x1) - a.x0) / a.width)


def _width_pt(fig, s, **kw):
    t = fig.text(0, 0, s, **kw)
    w = t.get_window_extent(fig.canvas.get_renderer()).width * 72 / fig.dpi
    t.remove()
    return w


# --------------------------------------------------------------------------
# the layout audit

_NONE = (None, "None", "none", "", " ")


def _densify(poly, step):
    poly = np.asarray(poly, float)
    if len(poly) < 2:
        return poly
    out = [poly[:1]]
    for a, b in zip(poly[:-1], poly[1:]):
        k = max(int(np.ceil(np.hypot(*(b - a)) / step)), 1)
        out.append(a + np.linspace(0.0, 1.0, k + 1)[1:, None] * (b - a))
    return np.vstack(out)


def _inside(pts, box):
    if box is None or not len(pts):
        return pts
    x0, y0, x1, y1 = box.extents
    m = (pts[:, 0] >= x0 - 0.01) & (pts[:, 0] <= x1 + 0.01) & \
        (pts[:, 1] >= y0 - 0.01) & (pts[:, 1] <= y1 + 0.01)
    return pts[m]


def _geometry(fig, pt):
    """Every drawn line, marker, bar, band and arrow, in display units:
    (name, points, half-width, filled polygons, artist). A card or a shaded
    band that carries labels by design has the gid "container" or
    "background"; it is checked against the page only."""
    out = []

    def clip_of(a):
        return a.get_clip_box() if a.get_clip_on() else None

    for ax in fig.axes:
        for ln in ax.get_lines():
            if not ln.get_visible():
                continue
            xy = ln.get_transform().transform(np.asarray(ln.get_xydata(), float))
            ok = np.isfinite(xy).all(axis=1)
            box = clip_of(ln)
            if ln.get_linestyle() not in _NONE and ln.get_linewidth() > 0:
                runs, cur = [], []
                for p, good in zip(xy, ok):
                    if good:
                        cur.append(p)
                    elif cur:
                        runs.append(cur)
                        cur = []
                if cur:
                    runs.append(cur)
                pts = [_inside(_densify(r, 0.4 * pt), box) for r in runs]
                pts = np.vstack(pts) if pts else np.zeros((0, 2))
                out.append((f"line {ln.get_label()!r}", pts, 0.5 * ln.get_linewidth() * pt, [], ln))
            if ln.get_marker() not in _NONE:
                half = 0.5 * (ln.get_markersize() + ln.get_markeredgewidth()) * pt
                out.append((f"markers {ln.get_label()!r}", _inside(xy[ok], box), half, [], ln))
        patches = list(ax.patches)
        for t in ax.texts:
            if isinstance(t, Annotation) and t.arrow_patch is not None and t.get_visible():
                patches.append(t.arrow_patch)
        for p in patches:
            if not p.get_visible():
                continue
            polys = p.get_transform().transform_path(p.get_path()).to_polygons(closed_only=False)
            edge = p.get_linewidth() if p.get_edgecolor()[3] > 0 else 0.0
            box = None if p in [t.arrow_patch for t in ax.texts if isinstance(t, Annotation)] \
                else clip_of(p)
            pts = [_inside(_densify(v, 0.4 * pt), box) for v in polys if len(v)]
            pts = np.vstack(pts) if pts else np.zeros((0, 2))
            filled = [v for v in polys if p.get_fill() and p.get_facecolor()[3] > 0 and len(v) > 2]
            out.append((f"patch {type(p).__name__}", pts, 0.5 * edge * pt, filled, p))
        for c in ax.collections:
            if not c.get_visible():
                continue
            if isinstance(c, PathCollection):
                xy = c.get_offset_transform().transform(np.asarray(c.get_offsets(), float))
                sizes = np.broadcast_to(np.asarray(c.get_sizes(), float), (len(xy),))
                for p, s in zip(xy, sizes):
                    out.append(("scatter marker", p[None, :], 0.5 * np.sqrt(s) * pt, [], c))
                continue
            for path in c.get_paths():
                polys = c.get_transform().transform_path(path).to_polygons(closed_only=False)
                pts = [_inside(_densify(v, 0.4 * pt), clip_of(c)) for v in polys if len(v)]
                pts = np.vstack(pts) if pts else np.zeros((0, 2))
                out.append(("filled area", pts, 0.0, [v for v in polys if len(v) > 2], c))
    return out


def _labels(fig, r):
    """Every drawn label: (text, bbox, axes it belongs to or None)."""
    tick_ids, items = set(), []
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                tick_ids.update((id(tick.label1), id(tick.label2)))
            if not (ax.axison and axis.get_visible()):
                continue
            for tick in axis._update_ticks():
                for lab in (tick.label1, tick.label2):
                    if lab.get_visible() and lab.get_text().strip():
                        items.append((lab, lab.get_window_extent(r), ax))
    legends = [lg for lg in fig.findobj(Legend) if lg.get_visible()]
    in_legend = {id(t) for lg in legends for t in lg.findobj(Text)}
    owner = {}
    for ax in fig.axes:
        for t in ax.findobj(Text):
            owner.setdefault(id(t), ax)
    for t in fig.findobj(Text):
        if id(t) in tick_ids or id(t) in in_legend or not t.get_visible():
            continue
        if not t.get_text().strip():
            continue
        ax = owner.get(id(t))
        if ax is not None and not ax.axison and t in (ax.xaxis.label, ax.yaxis.label):
            continue
        items.append((t, t.get_window_extent(r), ax))
    for lg in legends:
        items.append((lg, lg.get_window_extent(r), lg.axes))
    return items, legends


def _name(a):
    if isinstance(a, Legend):
        return "legend [" + ", ".join(t.get_text() for t in a.get_texts())[:60] + "]"
    return f"text {a.get_text()!r}"


def _audit(fig, name):
    r = fig.canvas.get_renderer()
    fig.canvas.draw()
    pt = fig.dpi / 72.0
    items, legends = _labels(fig, r)
    geom = _geometry(fig, pt)
    W, H = fig.bbox.width, fig.bbox.height
    bad = []
    if _LOG.messages:
        bad += [f"logged: {m}" for m in _LOG.messages]
        _LOG.messages.clear()
    # type sizes and faces
    for t, _, _ in items:
        texts = t.get_texts() if isinstance(t, Legend) else [t]
        for s in texts:
            if s.get_fontsize() < MIN_PT - 1e-9:
                bad.append(f"{_name(s)}: {s.get_fontsize():.2f} pt < {MIN_PT} pt")
            if s.get_fontname() not in ("STIXGeneral", "cmtt10"):
                bad.append(f"{_name(s)}: font {s.get_fontname()}")
    # on the page, labels and everything drawn
    for t, b, _ in items:
        if b.x0 < 0 or b.y0 < 0 or b.x1 > W or b.y1 > H:
            bad.append(f"{_name(t)} leaves the page")
    for what, pts, half, _, _ in geom:
        if len(pts) and ((pts - half).min() < 0 or (pts[:, 0] + half).max() > W
                         or (pts[:, 1] + half).max() > H):
            bad.append(f"{what} leaves the page")
    # inside its panel, unless placed outside it on purpose
    for ax in fig.axes:
        if ax.get_gid() == "canvas":
            continue
        inner = ax.bbox.padded(-0.5 * pt)
        for t in ax.texts + ([ax.get_legend()] if ax.get_legend() else []):
            if t.get_gid() == "outside-ok" or not t.get_visible() or \
                    (isinstance(t, Text) and not t.get_text().strip()):
                continue
            b = t.get_window_extent(r)
            if b.x0 < inner.x0 or b.y0 < inner.y0 or b.x1 > inner.x1 or b.y1 > inner.y1:
                bad.append(f"{_name(t)} leaves its panel")
    # not over another panel (a twin shares its panel)
    panels = [ax for ax in fig.axes if ax.get_gid() != "canvas"]
    for t, b, own in items:
        for ax in panels:
            if own is not None and np.allclose(ax.bbox.extents, own.bbox.extents):
                continue
            if b.overlaps(ax.bbox.padded(-0.25 * pt)):
                bad.append(f"{_name(t)} intrudes on another panel")
    # labels apart from each other
    pad = 1.0 * pt
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i][1], items[j][1]
            if a.x0 < b.x1 + pad and b.x0 < a.x1 + pad and a.y0 < b.y1 + pad and b.y0 < a.y1 + pad:
                bad.append(f"{_name(items[i][0])} touches {_name(items[j][0])}")
    # labels and legends apart from everything drawn
    for t, b, _ in items:
        own_arrow = t.arrow_patch if isinstance(t, Annotation) else None
        for what, pts, half, filled, art in geom:
            if art is own_arrow or art.get_gid() in ("background", "container"):
                continue
            e = half + pad
            if len(pts):
                hit = (pts[:, 0] > b.x0 - e) & (pts[:, 0] < b.x1 + e) & \
                      (pts[:, 1] > b.y0 - e) & (pts[:, 1] < b.y1 + e)
                if hit.any():
                    bad.append(f"{_name(t)} touches {what}")
                    continue
            probe = [(b.x0, b.y0), (b.x1, b.y0), (b.x0, b.y1), (b.x1, b.y1),
                     (0.5 * (b.x0 + b.x1), 0.5 * (b.y0 + b.y1))]
            if any(Path(v).contains_points(probe).any() for v in filled):
                bad.append(f"{_name(t)} lies on {what}")
    if bad:
        raise ValueError(f"{name}: layout defects\n  " + "\n  ".join(dict.fromkeys(bad)))


def _save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    _freeze(fig)
    if abs(fig.get_figwidth() - TEXTWIDTH) > 1e-9:
        raise ValueError(f"{name}: width {fig.get_figwidth()} in, not the text width")
    _audit(fig, name)
    path = os.path.join(FIG, name)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    with open(path, "rb") as fh:
        box = re.search(rb"/MediaBox \[ *0 +0 +([\d.]+) +([\d.]+) *\]", fh.read())
    if box is None or abs(float(box.group(1)) - 72 * TEXTWIDTH) > 0.01:
        raise ValueError(f"{name}: page box {box and box.groups()} is not the text width")


# --------------------------------------------------------------------------
# the overview (Section 1): what a measured distance is made of, to scale on
# one benchmark cell, and the three stages of an evaluation

PALE, EDGE, GLYPH = "#f6f6f3", "#d5d4cf", "#a3a29d"
WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
DEEP = "#0f7a54"         # the text tone of AQUA
OVERVIEW_CELL, OVERVIEW_NS = "MagicTelescope:E1", (250, 1000, 4000)


def _overview_measurement(fig, W, H, rect, cells):
    """Panel (a): the same generator of the same table at three sizes. The
    curves are normal densities with the measured means and standard
    deviations of the squared distance, scaled to one height."""
    ax = fig.add_axes([rect[0] / W, rect[1] / H, rect[2] / W, rect[3] / H])
    top = 0.60
    for i, c in enumerate(cells):
        y = float(len(cells) - 1 - i)
        ax.axhline(y, color=EDGE, lw=0.6, zorder=1)
        for mean, sd, face, edge, alpha in (
                (c["floor2"], c["floor2_sd"], GRAY, "#6f6e69", 0.35),
                (c["d2_t1_mean"], c["d2_t1_sd"], BLUE, BLUE, 0.28)):
            x = np.linspace(mean - 3.6 * sd, mean + 3.6 * sd, 241)
            z = y + top * np.exp(-0.5 * ((x - mean) / sd) ** 2)
            ax.fill_between(x, y, z, color=face, alpha=alpha, lw=0, zorder=2)
            ax.plot(x, z, color=edge, lw=1.1, zorder=3)
        # the correction: from the plug-in mean to the debiased distance
        ax.annotate("", xy=(c["range2"] + 0.12, y), xytext=(c["d2_t1_mean"], y),
                    arrowprops=dict(arrowstyle="-|>", color=AQUA, lw=1.4, mutation_scale=8,
                                    shrinkA=0, shrinkB=0), zorder=4)
        ax.plot([c["range2"]], [y], marker="D", ms=5.0, color=AQUA, mec="white", mew=0.7,
                zorder=6)
        ax.plot([c["d2_t1_mean"]] * 2, [y, y + top], color=BLUE, lw=0.7, zorder=4)
        ax.text(c["range2"], y + 0.17, f"{c['range2']:.1f}", fontsize=7.6, color=DEEP,
                ha="center", va="bottom")
        ax.text(c["d2_t1_mean"] + 2.6 * c["d2_t1_sd"] + 0.12, y + 0.30,
                rf"$D^2 = {c['d2_t1_mean']:.1f}$", fontsize=7.6, color=INK, ha="left",
                va="center")
    ax.set_xlim(0, 10.6)
    ax.set_ylim(-0.12, len(cells) - 1 + 1.28)
    ax.set_yticks([len(cells) - 1 - i for i in range(len(cells))])
    ax.set_yticklabels([rf"$n = {_num(c['n_per_side'])}$" for c in cells], fontsize=8.2)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)
    ax.set_xticks(range(0, 11, 2))
    ax.set_xlabel("squared 2-Wasserstein distance", labelpad=2.0)
    y1 = len(cells) - 1 + 0.79
    c = cells[0]
    ax.text(c["floor2"], y1, "two samples of the\ndata law: the floor", fontsize=7.4,
            color=MUTED, ha="center", va="bottom", linespacing=1.12)
    ax.text(c["d2_t1_mean"], y1, "generated sample\nagainst the data", fontsize=7.4,
            color=SEQ[4], ha="center", va="bottom", linespacing=1.12)
    ax.text(0.5 * (c["range2"] + c["d2_t1_mean"]) - 0.12, len(cells) - 1 + 0.10,
            "minus the bias", fontsize=7.4, color=DEEP, ha="center", va="bottom")
    ax.text(c["range2"] + 0.42, y1, "debiased\ndistance", fontsize=7.4, color=DEEP, ha="center",
            va="bottom", linespacing=1.12)
    return ax


def fig_overview():
    """(a) What a measured distance is made of: the distance to be estimated,
    a bias and a spread, both of which shrink with n, on one cell of the
    resolution atlas. (b) The three stages of an evaluation, and below them
    the evidence, whose counts are read from the artifacts."""
    a, ha = _load("resolution_atlas.json")
    b, hb = _load("benchmark_floor_laws.json")
    t, ht = _load("trained_generators.json")
    m, hm = _load("trained_generators_more.json")
    if a is None or b is None or t is None or m is None:
        return None
    cells = [[c for c in a["cells"] if c["table"] == OVERVIEW_CELL and c["n_per_side"] == n][0]
             for n in OVERVIEW_NS]
    recs = b["records"]
    n_tables = len({r["source"] for r in recs})
    n_enc = len({r["dataset"].split(":")[1] for r in recs})
    P = t["protocol"]
    n_classes, n_seeds = len(P["generators"]["list"]), len(P["seeds"])
    more = len({x["tag"].split(":")[0] + (":E1" if x["tag"].endswith(":E1") else ":mixed")
                for x in m["training"]})             # one set of models per mixed table
    n_models = n_classes * n_seeds * (len(P["cells"]) + more)

    W, H = TEXTWIDTH, 4.42
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1], gid="canvas")
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.text(0.02, H - 0.09, "(a) A distance is a measurement: one generator, one table, "
            "three sample sizes", fontsize=9.0, fontweight="bold", va="center")
    _overview_measurement(fig, W, H, (0.74, 2.66, 5.20, 1.55), cells)

    # (b) the three stages
    y_title, y_head, h_head, y_body, h_body = 2.20, 1.78, 0.28, 0.56, 1.20
    ax.text(0.02, y_title, "(b) An evaluation in three stages", fontsize=9.0,
            fontweight="bold", va="center")
    widths, gap, x = (1.70, 1.90, 2.26), 0.05, 0.02
    stages = [("1", "Before training", "real rows only", SEQ[0], SEQ[5]),
              ("2", "Pilot", "ten replicates of the trained models", SEQ[2], "white"),
              ("3", "Evaluation", r"at the $n$ and $K$ now fixed", SEQ[4], "white")]
    lefts, nose = [], 0.11
    for (num, name, sub, col, ink), w in zip(stages, widths):
        # a chevron: the stages follow each other in time
        pts = [(x, y_head), (x + w - nose, y_head), (x + w, y_head + h_head / 2),
               (x + w - nose, y_head + h_head), (x, y_head + h_head)]
        if num != "1":
            pts.append((x + nose, y_head + h_head / 2))
        ax.add_patch(plt.Polygon(pts, closed=True, fc=col, ec="none", gid="container"))
        ax.text(x + 0.10 + (0.09 if num != "1" else 0.0), y_head + h_head / 2 - 0.005,
                f"{num}  {name}", fontsize=8.6, fontweight="bold", color=ink, va="center")
        bw = w - nose - 0.02
        ax.add_patch(FancyBboxPatch((x, y_body), bw, h_body,
                                    boxstyle="round,pad=0,rounding_size=0.05", fc=PALE, ec=EDGE,
                                    lw=0.7, gid="container"))
        ax.text(x + 0.09, y_body + h_body - 0.13, sub, fontsize=7.3, color=MUTED,
                style="italic", va="center")
        lefts.append((x, bw))
        x += w + gap - 0.02
    dy = 0.158

    def line(x0, k, s, **kw):
        kw = {"fontsize": 7.5, "va": "center", "color": INK, **kw}
        return ax.text(x0, y_body + h_body - 0.33 - k * dy, s, **kw)

    x1 = lefts[0][0] + 0.09
    for k, (sym, s) in enumerate([
            (r"$\hat\varphi_2(n)$", "the bias"), (r"$\hat\sigma_0$", "the spread"),
            (r"$\mathrm{MDS}(n)$", "the smallest shift"), ("", "a test detects"),
            (r"$n$", "a first size, to an"), ("", "order of magnitude")]):
        if sym:
            line(x1, k, sym, color=SEQ[4])
        line(x1 + 0.52, k, s)
    x2 = lefts[1][0] + 0.09
    gx = fig.add_axes([(x2 + 0.03) / W, (y_body + 0.20) / H, 0.70 / W, 0.66 / H])
    nn = np.logspace(0, 2.2, 100)
    gx.plot(nn, nn ** -0.5, color=BLUE, lw=1.5)
    gx.axhline(0.2, color=INK, lw=0.8, ls=(0, (3, 2)))
    gx.plot([25, 25], [0.05, 0.2], color=INK, lw=0.7, ls=(0, (1, 1.4)))
    gx.plot([25], [0.2], marker="o", color=INK, ms=3.6, mec="white", mew=0.5, zorder=4)
    gx.set_xscale("log")
    gx.set_yscale("log")
    for axis in (gx.xaxis, gx.yaxis):
        axis.set_major_locator(NullLocator())
        axis.set_minor_locator(NullLocator())
    gx.set_xlim(1, 10 ** 2.2)
    gx.set_ylim(0.05, 1.25)
    gx.text(10 ** 1.02, 0.62, r"$\mathrm{MDD}(n)$", fontsize=7.0, ha="left", va="center")
    gx.text(1.25, 0.133, r"$\Delta$", fontsize=7.4, ha="left", va="center")
    gx.text(25 / 1.3, 0.076, r"$n^*$", fontsize=7.4, ha="right", va="center")
    xr = x2 + 0.84
    for k, s in enumerate(["the spread of each", "comparison, and", r"the rows $n^*(\Delta)$",
                           "a difference needs;", r"$K$ generated rows", "per real row"]):
        line(xr, k, s)
    x3 = lefts[2][0] + 0.09
    for k, (q, s) in enumerate([("the data law?", "exact permutation test"),
                                ("copied rows?", "rank test of distances"),
                                ("close enough?", r"equivalence at $\delta_0$,"),
                                ("", r"upper bound for $W_2$"),
                                ("which is better?", "debiased difference,"),
                                ("", "skill against T0–T2")]):
        if q:
            line(x3, k, q, color=SEQ[4])
        line(x3 + 0.83, k, s)

    # the evidence
    y_ev = 0.20
    ax.plot([0.02, W - 0.02], [0.42, 0.42], color=EDGE, lw=0.7)
    items = [(f"{n_tables} public tables, {n_enc} encodings", "pre-specified protocol"),
             (f"{n_models} trained generators",
              f"{WORDS[n_classes]} model classes, {WORDS[n_seeds]} seeds"),
             ("machine-checked proofs", "Lean 4 and Mathlib")]
    ax.text(0.02, y_ev, "evidence", fontsize=8.2, fontweight="bold", va="center")
    for i, (main_line, sub_line) in enumerate(items):
        cx = 0.78 + 1.80 * i
        ax.text(cx, y_ev + 0.075, main_line, fontsize=7.6, va="center", fontweight="bold")
        ax.text(cx, y_ev - 0.085, sub_line, fontsize=7.1, color=MUTED, va="center")
    _save(fig, "fig_overview.pdf")
    return {"resolution_atlas.json": ha, "benchmark_floor_laws.json": hb,
            "trained_generators.json": ht, "trained_generators_more.json": hm}


# --------------------------------------------------------------------------
# data figures

def fig_affine():
    """E D^2 / phi2 over the dilation family: measured against
    lam + (1 - lam)^2 tau^2 / phi2 (top), and the part of the curves below the
    value of the exact generator, with the minimiser lam* (bottom)."""
    a, h = _load("affine_moments.json")
    if a is None:
        return None
    laws = [("corr_gaussian", "correlated Gaussian"), ("copula", "Gaussian copula"),
            ("t5", r"Student-$t_5$ marginals")]
    ns = sorted({c["n"] for c in a["cells"]})
    cols = dict(zip(ns, [SEQ[1], SEQ[3], SEQ[5]]))
    fig, axes = plt.subplots(2, 3, figsize=(TEXTWIDTH, 3.35), sharey="row", layout="constrained",
                             gridspec_kw={"height_ratios": [1.0, 0.95]})
    lam = np.linspace(0.45, 1.25, 641)
    z_lo, z_hi, zx = 0.83, 1.045, (0.68, 1.06)
    for j, (law, title) in enumerate(laws):
        up, lo = axes[0, j], axes[1, j]
        for ax in (up, lo):
            ax.axhline(1.0, color=INK, ls=(0, (4, 2)), lw=0.75, zorder=2)
        up.add_patch(plt.Rectangle((zx[0], z_lo), zx[1] - zx[0], z_hi - z_lo, fc=SHADE, ec=MUTED,
                                   lw=0.6, zorder=0, gid="background"))
        lo.axhspan(z_lo, 1.0, color=SEQ[0], alpha=0.28, lw=0, zorder=0, gid="background")
        for c in sorted([c for c in a["cells"] if c["law"] == law], key=lambda c: c["n"]):
            col = cols[c["n"]]
            curve = lam + (1 - lam) ** 2 * c["tau2"] / c["phi2"]
            pts = np.array(sorted((r["lam"], r["mean_d2"] / c["phi2"]) for r in c["rows"]
                                  if r["v_norm"] == 0.0))
            for ax in (up, lo):
                ax.plot(lam, curve, color=col, lw=1.25, zorder=3)
                ax.plot(pts[:, 0], pts[:, 1], ls="none", marker="o", ms=4.0, color=col,
                        mec="white", mew=0.6, zorder=5, label=rf"$n = {_num(c['n'])}$")
            ls_, m_ = c["lam_star_pred"], c["mean_d2_at_lam_star"] / c["phi2"]
            lo.plot([ls_, ls_], [z_lo, m_], color=col, lw=0.9, ls=(0, (1, 1.3)), zorder=3)
            lo.plot([ls_], [m_], ls="none", marker="D", ms=4.2, color=col, mec=INK, mew=0.8,
                    zorder=6)
            if c["n"] == ns[0]:
                side = 1 if law == "t5" else -1       # the side with room
                lo.annotate(rf"$-{100 * c['relative_gain_at_lam_star']:.1f}\%$", xy=(ls_, m_),
                            xytext=(4 * side, -6), textcoords="offset points",
                            ha="left" if side > 0 else "right", va="top", fontsize=7.8)
        up.set_title(title)
        up.set_xlim(0.45, 1.25)
        up.set_xticks([0.6, 0.8, 1.0, 1.2])
        up.set_ylim(0.75, 2.6)
        up.set_yticks([1.0, 1.5, 2.0, 2.5])
        lo.set_xlim(*zx)
        lo.set_xticks([0.7, 0.8, 0.9, 1.0])
        lo.set_ylim(z_lo, z_hi)
        lo.set_yticks([0.85, 0.9, 0.95, 1.0])
        for ax in (up, lo):
            ax.grid(True)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\mathbb{E}\,D^2 / \varphi_2(n)$")
    axes[0, 0].legend(loc="upper right", handlelength=1.0)
    handle = [Line2D([], [], ls="none", marker="D", ms=4.2, color=SEQ[2], mec=INK, mew=0.8,
                     label=r"minimum, at $\lambda^*$"),
              Line2D([], [], color=INK, lw=0.75, ls=(0, (4, 2)), label="exact generator")]
    axes[1, 1].legend(handles=handle, loc="lower left", handlelength=1.7)
    _row_xlabel(fig, axes[1], r"dilation factor $\lambda$")
    _save(fig, "fig_affine.pdf")
    return {"affine_moments.json": h}


def fig_statistics():
    """Power of the permutation test with five statistics, and of a classifier
    test and MMDAgg on the same draws (Section 4.5)."""
    a, h = _load("statistic_comparison.json")
    b, hb = _load("statistic_baselines.json")
    if a is None or b is None:
        return None
    extra = {(r["kind"], r["name"], r["value"]): r["power"] for r in b["rows"]}
    for r in a["rows"]:
        r["power"] = {**r["power"], **extra[(r["kind"], r["name"], r["value"])]}
    # the distance of the paper in front, the others by how they see dependence
    stats = [("w2sq", r"$D^2$", BLUE, "o", "-", 1.9),
             ("sinkhorn", "Sinkhorn divergence", AQUA, "s", "-", 1.1),
             ("mmdagg", "MMDAgg", GOLD, "X", (0, (2, 1)), 1.1),
             ("c2st", "classifier test", INK, "P", (0, (5, 1.5, 1, 1.5)), 1.1),
             ("sliced_w2", r"sliced $W_2$", ORANGE, "^", (0, (4, 1.5)), 1.1),
             ("energy_u", "energy distance", VIOLET, "D", (0, (3, 1, 1, 1)), 1.1),
             ("mmd2_u", "squared MMD", GRAY, "v", (0, (1, 1.2)), 1.1)]
    syn = [r for r in a["rows"] if r["kind"] == "synthetic"]
    null = [r for r in syn if r["name"] == "null"][0]
    fams = [("translation", "(a) translation"), ("contraction", "(b) contraction"),
            ("shrinkage", "(c) dependence")]
    t2 = [r for r in a["rows"] if r["kind"] == "table" and r["name"].endswith("|T2")]
    tables = sorted({r["name"].split(":")[0] for r in t2}, key=lambda s: (-len(s), s))
    ns = sorted({int(r["value"]) for r in t2})
    fig = plt.figure(figsize=(TEXTWIDTH, 3.7), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.0, 0.86])
    axes = top.subplots(1, 3, sharey=True)
    for ax, (fam, title) in zip(axes, fams):
        rows = [null] + sorted([r for r in syn if r["name"] == fam], key=lambda r: r["value"])
        x = [r["value"] for r in rows]
        ax.axhline(0.05, color=GRAY, lw=0.6, ls=(0, (2, 2)), zorder=1)
        for key, lab, c, m, ls, lw in reversed(stats):
            ax.plot(x, [r["power"][key] for r in rows], color=c, marker=m, ls=ls, lw=lw,
                    ms=4.4 if key == "w2sq" else 3.7, mec="white", mew=0.5, label=lab, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{v:g}" for v in x])
        ax.set_xlim(x[0] - 0.1, x[-1] + 0.1)
        ax.set_xlabel(r"$W_2(P,Q)\,/\,\mathrm{MDS}$")
        ax.set_title(title)
        ax.set_ylim(-0.03, 1.05)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
        ax.grid(True)
    axes[0].set_ylabel("power")
    # the Gaussian reference T2 on two benchmark tables: one row per statistic,
    # from the smaller size (open) to the larger (filled)
    bx = bottom.subplots(1, 2, sharey=True)
    for k, (ax, tab) in enumerate(zip(bx, tables)):
        ax.axvline(0.05, color=GRAY, lw=0.6, ls=(0, (2, 2)), zorder=1)
        for i, (key, lab, c, m, ls, lw) in enumerate(stats):
            v = [[r["power"][key] for r in t2 if r["name"].split(":")[0] == tab
                  and int(r["value"]) == n][0] for n in ns]
            ax.plot(v, [i, i], color=c, lw=2.0, alpha=0.45, zorder=2)
            ax.plot(v[1:], [i], ls="none", marker=m, ms=5.4, color=c, mec="white", mew=0.5,
                    zorder=4)
            ax.plot(v[:1], [i], ls="none", marker=m, ms=5.0, mfc="white", mec=c, mew=1.1,
                    zorder=5)
        ax.set_yticks(range(len(stats)))
        ax.set_yticklabels([s[1] for s in stats])
        ax.set_ylim(len(stats) - 0.45, -0.6)
        ax.set_xlim(-0.03, 1.05)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
        ax.set_xlabel("power")
        ax.set_title(f"({'de'[k]}) T2 against")
        ax.grid(True, axis="x")
        ax.tick_params(axis="y", length=0)
    handles, labs = axes[0].get_legend_handles_labels()
    top.legend(handles[::-1], labs[::-1], ncol=4, loc="outside upper center", handlelength=2.6,
               columnspacing=1.7)
    key = [Line2D([], [], ls="none", marker="o", ms=5.0, mfc="white", mec=INK, mew=1.0,
                  label=rf"$n = {ns[0]}$"),
           Line2D([], [], ls="none", marker="o", ms=5.4, color=INK, mec="white", mew=0.5,
                  label=rf"$n = {ns[1]}$")]
    bx[0].legend(handles=key, loc="center left", bbox_to_anchor=(0.30, 0.76), handlelength=1.0)
    _freeze(fig)
    for ax, tab in zip(bx, tables):      # the table's name in the type of the text
        x0 = (_width_pt(fig, ax.get_title("left"), fontsize=8.5) + 5.0) / (ax.bbox.width * 72 / fig.dpi)
        ax.text(x0, ax.title.get_position()[1], tab, transform=ax.title.get_transform(),
                fontsize=8.0, family=TT, va="baseline", gid="outside-ok")
    _save(fig, "fig_statistics.pdf")
    return {"statistic_comparison.json": h, "statistic_baselines.json": hb}


def fig_resolution_atlas():
    a, h = _load("resolution_atlas.json")
    b, hb = _load("benchmark_floor_laws.json")
    if a is None or b is None:
        return None
    qual = set(b["summary"]["qualifying"])
    encs = [("E1", "E1: standardised"), ("E1r", "E1r: normal scores"), ("E2", "E2: integer codes"),
            ("E2oh", "E2oh: indicators")]
    ns = sorted({c["n_per_side"] for c in a["cells"]})
    fig, axes = plt.subplots(1, 4, figsize=(TEXTWIDTH, 2.35), sharey=True, sharex=True,
                             layout="constrained")
    y_lo, y_hi = 0.012, 400
    for ax, (e, title) in zip(axes, encs):
        ax.axhspan(1.0, y_hi, color=SHADE, lw=0, zorder=0, gid="background")
        tables = sorted({c["table"] for c in a["cells"] if c["table"].endswith(":" + e)},
                        key=lambda t: (t.startswith("adult"), t in qual, t))
        for t in tables:
            cs = sorted([c for c in a["cells"] if c["table"] == t], key=lambda c: c["n_per_side"])
            n = [c["n_per_side"] for c in cs]
            r = [max(c["rho2"], 1e-3) for c in cs]
            case = t.startswith("adult:")
            col = ORANGE if case else BLUE if t in qual else "#a9a8a3"
            if t in qual:
                ci = np.clip([c["rho2_ci90"] for c in cs], y_lo, y_hi)
                ax.fill_between(n, ci[:, 0], ci[:, 1], color=col, alpha=0.13, lw=0, zorder=1,
                                gid="background")
            ax.plot(n, r, color=col, lw=1.7 if case else 1.05 if t in qual else 0.8,
                    marker="o" if t in qual else None, ms=3.4, mec="white", mew=0.45,
                    zorder=5 if case else 3 if t in qual else 2)
        ax.axhline(1.0, color=INK, ls=(0, (4, 2)), lw=0.75, zorder=4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=8.2)
        ax.grid(True, which="major")
    ax = axes[0]
    ax.set_xlim(ns[0] / 1.3, ns[-1] * 1.3)
    ax.xaxis.set_major_locator(FixedLocator([ns[0], ns[2], ns[4]]))
    ax.xaxis.set_minor_locator(FixedLocator([ns[1], ns[3]]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticklabels([_n(v) for v in (ns[0], ns[2], ns[4])])
    ax.set_ylim(y_lo, y_hi)
    ax.yaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100]))
    ax.set_yticklabels(["0.1", "1", "10", "100"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel(r"resolution ratio $\rho^2(n)$")
    axes[3].text(ns[0] / 1.15, 150, "not resolved", fontsize=7.4, color=MUTED, style="italic",
                 va="center")
    axes[3].text(ns[0] / 1.15, 0.022, "resolved", fontsize=7.4, color=MUTED, style="italic",
                 va="center")
    # the slope of the rule
    gx = np.array([500.0, 4000.0])
    axes[2].plot(gx, 0.062 * (gx / gx[0]) ** -0.5, color=INK, lw=1.0, zorder=4)
    axes[2].text(560, 0.0225, r"$n^{-1/2}$", fontsize=7.8, ha="left", va="center")
    key = [Line2D([], [], color=BLUE, lw=1.05, marker="o", ms=3.4, mec="white", mew=0.45,
                  label=r"qualifying cell, $90\%$ interval"),
           Line2D([], [], color="#a9a8a3", lw=0.8, label="other cell"),
           Line2D([], [], color=ORANGE, lw=1.7, label="adult")]
    lg = fig.legend(handles=key, ncol=3, loc="outside upper center", handlelength=2.2)
    lg.get_texts()[2].set_family(TT)
    _row_xlabel(fig, axes, "$n$ per side")
    _save(fig, "fig_resolution_atlas.pdf")
    return {"resolution_atlas.json": h, "benchmark_floor_laws.json": hb}


def fig_prescription():
    """The floor law beyond its fitting grid (Appendix C.4), on the qualifying
    cells with rows outside their pools: (a) the law fitted on the grid and
    its extension, against the floor measured on the grid and, replicate by
    replicate, on rows outside the pool; (b) the calibrated 90% prescription
    interval and the specification envelope for the measured floor, against
    the size at which it was measured."""
    a, h = _load("prescription_validation.json")
    b, hb = _load("benchmark_floor_laws.json")
    if a is None or b is None or not a.get("rows") or "outside_max_norm" not in a["rows"][0]:
        return None
    recs = {r["dataset"]: r for r in b["records"]}
    rows = [r for r in a["rows"] if r["qualifies"]]
    solves = a["solves"]
    cells = sorted({r["dataset"] for r in rows},
                   key=lambda t: (-max(r["n"] for r in rows if r["dataset"] == t), t.lower()))
    marks = dict(zip(cells, ["o", "s", "^", "D", "v", "P"]))
    cols = dict(zip(cells, [BLUE, ORANGE, AQUA, VIOLET, GRAY, INK]))
    gmax = max(r["grid_max"] for r in rows)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 3.05), layout="constrained",
                                 gridspec_kw={"width_ratios": [1.12, 1.0]})

    # (a) the law and the measurements, each named at the start of its line
    pts = []
    for t in cells:
        rec = recs[t]

        def fit(n, rec=rec):
            return rec["C"] * np.power(n, -1.0 / rec["d_eff"])

        rr = [r for r in rows if r["dataset"] == t]
        for r in rr:   # the law drawn is the one the experiment extrapolated
            assert abs(r["predicted_floor"] / fit(r["n"]) - 1) < 1e-9, t
        ng = np.asarray(rec["n_grid"], float)
        top = max(r["n"] for r in rr)
        x_in = np.geomspace(ng[0], ng[-1], 60)
        x_out = np.geomspace(ng[-1], top, 30)
        ax.plot(x_in, fit(x_in), color=cols[t], lw=1.2, zorder=2)
        ax.plot(x_out, fit(x_out), color=cols[t], lw=1.2, ls=(0, (3, 2)), zorder=2)
        ax.plot(ng, rec["floors"], ls="none", marker=marks[t], mfc="white", mew=0.9,
                color=cols[t], ms=3.8, zorder=3)
        pts += [(t, s["n"], s["d"]) for s in solves if s["tag"] == t]
    ys = sorted([d for _, _, d in pts] + [f for t in cells for f in recs[t]["floors"]])
    y_hi = 1.45 * max(y for y in ys if y < 50 * np.median(ys))
    y_lo = 0.78 * min(ys)
    off = [(t, n, d) for t, n, d in pts if d > y_hi]
    for t, n, d in pts:
        if d <= y_hi:
            ax.plot([n], [d], ls="none", marker=marks[t], color=cols[t], ms=4.2, mec="white",
                    mew=0.45, zorder=4)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ns_all = sorted({int(v) for t in cells for v in recs[t]["n_grid"]} | {r["n"] for r in rows})
    x_right = ns_all[-1] * 1.45
    ax.set_xlim(ns_all[0] / 1.35, x_right)
    ax.set_ylim(y_lo, y_hi)
    ax.axvspan(gmax * 2 ** 0.5, x_right, color=SHADE, lw=0, zorder=0, gid="background")
    ax.text(np.sqrt(gmax * 2 ** 0.5 * x_right), 1.1, "beyond\nthe grid", fontsize=7.4,
            color=MUTED, ha="center", va="center", style="italic", linespacing=1.05)
    for t, n, d in off:      # a replicate above the axis: an arrow at its size, with its value
        ax.annotate("", xy=(n, y_hi), xytext=(n, y_hi / 1.6),
                    arrowprops=dict(arrowstyle="-|>", color=cols[t], lw=1.0, mutation_scale=8,
                                    shrinkA=0, shrinkB=0))
        ax.text(n / 1.12, y_hi / 1.27, _n(round(d)), ha="right", va="center", fontsize=7.8,
                color=INK)
    major = [ns_all[0], 1000, gmax]
    ax.xaxis.set_major_locator(FixedLocator(major + [ns_all[-1]]))
    # a minor tick at every other size, except one that would double a major tick
    ax.xaxis.set_minor_locator(FixedLocator(
        [v for v in ns_all if min(abs(np.log2(v / m)) for m in major) > 0.1]))
    ax.set_xticklabels([_n(v) for v in major + [ns_all[-1]]])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    yt = [v for v in (0.5, 1, 2, 5) if y_lo <= v <= y_hi]
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.set_yticklabels([f"{v:g}" for v in yt])
    ax.set_xlabel("$n$ per side")
    ax.set_ylabel(r"floor $\varphi(n)$")
    ax.set_title("(a) the law on and beyond its grid")
    ax.grid(True, axis="y", which="major")
    state = [Line2D([], [], color=INK, lw=1.2, marker="o", mfc="white", mew=0.9, ms=3.8,
                    label="fitted, on the pool"),
             Line2D([], [], color=INK, lw=1.2, ls=(0, (3, 2)), marker="o", mec="white", mew=0.45,
                    ms=4.2, label="extended, rows outside it")]
    lg = ax.legend(handles=state, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2,
                   handlelength=2.4, columnspacing=1.4)
    lg.set_gid("outside-ok")

    # (b) intervals in units of the size at which the floor was measured; the
    # point prescription is the centre of its interval
    order = sorted(rows, key=lambda r: (not r["beyond_grid"], cells.index(r["dataset"]), r["n"]))
    n_beyond = sum(r["beyond_grid"] for r in order)
    x_lo, x_hi = 0.12, 1.75
    ys_b = []
    for i, r in enumerate(order):
        y = -(i + 1.0) if r["beyond_grid"] else -(i + 2.6)   # a header row above each group
        t = r["dataset"]
        lo, hi = r["interval"][0] / r["n"], r["interval"][1] / r["n"]
        elo, ehi = r["interval_envelope"][0] / r["n"], r["interval_envelope"][1] / r["n"]
        if ehi < x_lo:   # the whole interval lies below the axis: mark it at the edge
            bx.annotate("", xy=(x_lo, y), xytext=(x_lo * 1.75, y),
                        arrowprops=dict(arrowstyle="-|>", color=cols[t], lw=1.4,
                                        mutation_scale=8, shrinkA=0, shrinkB=0))
        else:
            bx.plot([max(elo, x_lo), ehi], [y, y], color=cols[t], lw=0.9, zorder=2)
            for e in (elo, ehi):
                bx.plot([e, e], [y - 0.24, y + 0.24], color=cols[t], lw=0.9, zorder=2)
            bx.plot([max(lo, x_lo), hi], [y, y], color=cols[t], lw=4.2, alpha=0.55,
                    solid_capstyle="butt", zorder=3)
            mid = np.sqrt(lo * hi)
            bx.plot([mid], [y], ls="none", marker=marks[t], ms=4.4, color=cols[t], mec="white",
                    mew=0.6, zorder=4)
        ys_b.append((y, t, r["n"]))
    bx.axvline(1.0, color=INK, lw=0.75, ls=(0, (4, 2)), zorder=1)
    bx.set_xscale("log")
    bx.set_xlim(x_lo, x_hi)
    bx.xaxis.set_major_locator(FixedLocator([0.2, 0.5, 1.0]))
    bx.set_xticklabels(["0.2", "0.5", "1"])
    bx.xaxis.set_minor_formatter(NullFormatter())
    bx.set_yticks([y for y, _, _ in ys_b])
    bx.set_yticklabels([t for _, t, _ in ys_b], family=TT, fontsize=7)
    bx.tick_params(axis="y", length=0)
    bx.axhline(-(n_beyond + 0.8), color=EDGE, lw=0.7)
    for y, s in ((0.0, "beyond the grid"), (-(n_beyond + 1.6), "at the edge of the grid")):
        bx.text(x_lo * 1.05, y, s, ha="left", va="center", fontsize=7.4, color=MUTED,
                style="italic")
    y_bot = -(len(order) + 2.6) - 0.1
    bx.set_ylim(y_bot, 0.7)
    bx.set_xlabel("prescribed size / measured size")
    bx.set_title("(b) prescription intervals")
    bx.grid(True, axis="x")
    # the size at which each floor was measured, on the right
    by = bx.twinx()
    by.set_ylim(y_bot, 0.7)
    by.set_yticks([y for y, _, _ in ys_b])
    sizes = [_n(n) for _, _, n in ys_b]
    by.set_yticklabels(sizes, fontsize=7)
    # a column of numbers, set flush right
    by.tick_params(axis="y", length=0, pad=1.5 + max(_width_pt(fig, s, fontsize=7) for s in sizes))
    for lab in by.get_yticklabels():
        lab.set_horizontalalignment("right")
    for side in ("left", "right", "top", "bottom"):
        by.spines[side].set_visible(False)
    by.set_ylabel("$n$ per side", labelpad=4, fontsize=7.5, color=MUTED)
    key = [Line2D([], [], color=INK, lw=4.2, alpha=0.55, label=r"calibrated $90\%$ interval"),
           Line2D([], [], color=INK, lw=0.9, marker="|", ms=5.5, mew=0.9, label="envelope")]
    lg = bx.legend(handles=key, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2,
                   handlelength=2.2, columnspacing=1.4)
    lg.set_gid("outside-ok")
    _save(fig, "fig_prescription.pdf")
    return {"prescription_validation.json": h, "benchmark_floor_laws.json": hb}


CLASSES = {"copula": ("copula", VIOLET, "o"), "gmm": ("mixture", BLUE, "s"),
           "vae": ("autoencoder", ORANGE, "^"), "ddpm": ("diffusion", AQUA, "D")}
CELL_STYLES = ["-", (0, (4, 1.5)), (0, (1, 1.2))]


def fig_trained_generators():
    """The first study of trained generators: the calibration of the design
    step, the variance of training, and the drift of the debiased distance.
    A class keeps its colour and marker, a table its line style."""
    a, h = _load("trained_generators.json")
    if a is None:
        return None
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.72), layout="constrained",
                                     gridspec_kw={"width_ratios": [1.12, 1.2, 1.2]})
    cal = a["summary"]["power_calibration"]

    def area(pairs):
        return 14 + 3.2 * np.sqrt(pairs)

    ax.plot([0, 1], [0, 1], color=INK, ls=(0, (4, 2)), lw=0.75, zorder=1)
    ax.scatter([c["mean_predicted"] for c in cal], [c["mean_observed"] for c in cal],
               s=[area(c["pairs"]) for c in cal], color=BLUE, edgecolor="white", lw=0.7,
               zorder=3, clip_on=False)
    place = [(0.17, 0.045, "left"), (0.25, 0.455, "right"), (0.44, 0.72, "right"),
             (0.65, 0.835, "right"), (0.88, 0.985, "right")]
    for c, (px, py, ha) in zip(cal, place):
        ax.text(px, py, f"{c['pairs']}", fontsize=7.4, color=MUTED, ha=ha, va="center")
    ax.set_xlim(0, 1.03)
    ax.set_ylim(0, 1.03)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("predicted power")
    ax.set_ylabel("observed rejection rate")
    ax.set_title("(a) calibration, pairs per bin")
    ax.grid(True)
    cells = list(a["cells"])
    style = dict(zip(cells, CELL_STYLES))
    grid_n = sorted({int(n) for c in a["cells"].values() for n in c["classes"]["gmm"]})
    # the copula's fit is deterministic: no training variance, nothing to plot
    for g in ("gmm", "ddpm", "vae"):
        name, col, mk = CLASSES[g]
        for cell in cells:
            v = a["cells"][cell]["classes"][g]
            bx.plot(grid_n, [v[str(n)]["train_over_sampling"] for n in grid_n], color=col,
                    marker=mk, ms=3.8, mec="white", mew=0.5, lw=1.15, ls=style[cell], zorder=3)
    bx.axhline(1.0, color=INK, lw=0.75, ls=(0, (4, 2)), zorder=1)
    # linear scale: the analysis-of-variance estimate is truncated at zero,
    # which a logarithmic axis would drop
    bx.set_ylim(-0.08, 3.62)
    bx.set_yticks([0, 1, 2, 3])
    bx.set_ylabel("training / sampling variance", labelpad=1.5)
    bx.set_title("(b) training variance")
    # (c) the debiased distance across sizes: change from the smallest size in
    # units of the minimum detectable difference at the largest
    cx.axhspan(-1, 1, color=SHADE, lw=0, gid="background", zorder=0)
    for cell in cells:
        cor = a["cells"][cell]["corrected"]
        for g, v in cor["classes"].items():
            name, col, mk = CLASSES[g]
            y = [(v["debiased_mean"][str(n)] - v["debiased_mean"][str(grid_n[0])])
                 / cor["mdd_top"] for n in grid_n]
            cx.plot(grid_n, y, color=col, ls=style[cell], lw=1.15, marker=mk, ms=3.8,
                    mec="white", mew=0.5, zorder=3)
    cx.set_ylim(-1.15, 3.4)
    cx.set_yticks([-1, 0, 1, 2, 3])
    cx.set_ylabel(r"change in $\hat\delta^2$ / MDD", labelpad=1.5)
    cx.set_title("(c) debiased distance")
    cx.text(grid_n[0] / 1.08, -0.80, "within one MDD", fontsize=7.4, color=MUTED, style="italic",
            va="center")
    for z in (bx, cx):
        z.set_xscale("log")
        z.xaxis.set_major_locator(FixedLocator(grid_n))
        z.xaxis.set_minor_locator(NullLocator())
        z.set_xticklabels([_n(n) for n in grid_n])
        z.set_xlim(grid_n[0] / 1.18, grid_n[-1] * 1.18)
        z.set_xlabel("$n$ per side")
        z.grid(True)
    handles = [Line2D([], [], color=c, marker=m, ms=4.2, mec="white", mew=0.5, lw=1.15, label=n)
               for n, c, m in CLASSES.values()]
    handles += [Line2D([], [], color=MUTED, lw=1.15, ls=style[c], label=c.split(":")[0])
                for c in cells]
    lg = fig.legend(handles=handles, ncol=7, loc="outside upper center", handlelength=1.75,
                    columnspacing=1.0, handletextpad=0.4)
    for t in lg.get_texts()[4:]:
        t.set_family(TT)
        t.set_fontsize(7.0)
    _save(fig, "fig_trained_generators.pdf")
    return {"trained_generators.json": h}


def fig_statistical_term():
    """The statistical term against its bracket (Appendix D.2)."""
    a, h = _load("statistical_term.json")
    if a is None:
        return None
    rows = a["rows"]
    dims = sorted({r["d"] for r in rows})
    ns = sorted({r["N"] for r in rows})
    full = [N for N in ns if {r["d"] for r in rows if r["N"] == N} == set(dims)]
    N0 = full[len(full) // 2] if len(full) > 1 else full[0]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.35), layout="constrained")
    rs = sorted([r for r in rows if r["N"] == N0], key=lambda r: r["d"])
    d = [r["d"] for r in rs]
    lo = [r["bracket_low"] for r in rs]
    hi = [r["bracket_high"] for r in rs]
    ax.fill_between(d, lo, hi, color=SEQ[0], alpha=0.4, lw=0, zorder=1, gid="background")
    ax.plot(d, hi, color=SEQ[4], lw=1.6, zorder=2)
    ax.plot(d, [r["S_over_tau_lower"] for r in rs], color=ORANGE, marker="D", ms=4.6, ls="none",
            mec="white", mew=0.6, zorder=3)
    ax.plot(d, lo, color=SEQ[4], lw=1.2, ls=(0, (3, 2)), zorder=2)
    ax.axhline(1.0, color=INK, lw=0.75, ls=(0, (4, 2)), zorder=1)
    ax.text(8.0, 1.05, "constant generator", fontsize=7.4, va="bottom", ha="left")
    ax.text(15.5, 0.655, r"upper end $\varphi_2(N)^{1/2}$", fontsize=7.8, color=SEQ[5], ha="left",
            va="center")
    ax.text(33, 0.33, r"lower end $\varphi(N)/2$", fontsize=7.8, color=SEQ[5], ha="left",
            va="center")
    ax.annotate(r"dual bound on $(\mathbb{E}\,S^2)^{1/2}$", xy=(64, 1.13), xytext=(20, 1.42),
                fontsize=7.8, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1, shrinkB=5))
    for z in (ax, bx):
        z.set_xscale("log", base=2)
        z.xaxis.set_major_locator(FixedLocator(dims))
        z.xaxis.set_minor_locator(NullLocator())
        z.set_xticklabels([str(v) for v in dims])
        z.set_xlabel("dimension $d$")
        z.grid(True)
    ax.set_xlim(dims[0] / 1.2, dims[-1] * 1.2)
    ax.set_ylabel(r"multiple of $\tau$")
    ax.set_title(rf"(a) the bracket at $N = {_num(N0)}$")
    ax.set_ylim(0, 1.6)
    ax.set_yticks([0, 0.5, 1.0, 1.5])
    marks = ["o", "s", "^", "D"]
    cols = [SEQ[1], SEQ[3], SEQ[5], INK]
    for k, N in enumerate(ns):
        rN = sorted([r for r in rows if r["N"] == N], key=lambda r: r["d"])
        bx.plot([r["d"] for r in rN], [100.0 / r["ratio_r_over_S"] for r in rN],
                color=cols[k], marker=marks[k], ms=4.4, mec="white", mew=0.6, lw=1.3,
                label=rf"$N = {_num(N)}$", zorder=3)
    bx.axhline(100, color=INK, lw=0.75, ls=(0, (4, 2)), zorder=1)
    bx.set_xlim(dims[0] / 1.2, dims[-1] * 1.2)
    bx.set_ylim(93, 100.6)
    bx.set_yticks([94, 96, 98, 100])
    bx.set_ylabel("dual bound / upper end (%)")
    bx.set_title("(b) share of the upper end attained")
    bx.legend(loc="lower right")
    _save(fig, "fig_statistical_term.pdf")
    return {"statistical_term.json": h}


def fig_ppc_cost():
    """Where the time goes: each step of the exact output-space distance and
    of the plan-pullback bound at the largest N (Appendix D.7)."""
    a, h = _load("plan_pullback_cost.json")
    if a is None:
        return None
    rows = a["rows"]
    N = max(r["N"] for r in rows)
    ms = sorted({r["m"] for r in rows})
    steps = [("decoding", "#c9c8c3"), ("cost matrix", BLUE), ("assignment", ORANGE),
             ("output distances", AQUA)]
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.45), sharey=True, layout="constrained")
    xmax = max(r["seconds_exact"] for r in rows if r["N"] == N) * 1.04
    for ax, (dec, title) in zip(axes, [("tanh", "(a) saturating decoder"),
                                       ("linear", "(b) linear decoder")]):
        yt, yl = [], []
        for i, m in enumerate(ms):
            s = [r for r in rows if r["decoder"] == dec and r["m"] == m and r["N"] == N][0]["seconds"]
            parts = {"exact": [s["decode"], s["cost_output"], s["assign_output"], 0.0],
                     "bound": [s["decode"], s["cost_latent"], s["assign_latent"], s["pair"]]}
            total = {k: sum(v) for k, v in parts.items()}
            for j, route in enumerate(("exact", "bound")):
                y = i * 2.7 + j
                left, before = 0.0, 0.0
                for (lab, c), v in zip(steps, parts[route]):
                    if v > 0:
                        ax.barh(y, v, left=left, height=0.74, color=c, lw=0,
                                label=lab if (i == 0 and j == 1) else None)
                        if min(v, before) > 0.012 * xmax:    # a gap between touching steps
                            ax.plot([left, left], [y - 0.37, y + 0.37], color="white", lw=0.8,
                                    zorder=3)
                    left, before = left + v, v
                faster = route == "bound"
                ax.text(left + xmax * 0.015, y, f"{left:.1f} s", va="center", fontsize=7.4,
                        color=INK)
                if faster:
                    gain = total["exact"] / total["bound"]
                    word = "faster" if gain >= 1 else "slower"
                    ax.text(xmax * 1.31, y, rf"{max(gain, 1 / gain):.1f}$\times$ {word}",
                            va="center", ha="right", fontsize=7.4,
                            color=DEEP if gain >= 1 else "#b0441a")
                yt.append(y)
                yl.append(route)
            if ax is axes[0]:
                ax.text(-0.17, i * 2.7 + 0.5, rf"$m = {_num(m)}$",
                        transform=ax.get_yaxis_transform(), ha="right", va="center",
                        fontsize=8, gid="outside-ok")
        ax.set_yticks(yt)
        ax.set_yticklabels(yl)
        ax.set_xlim(0, xmax * 1.33)
        ax.set_xticks([0, 20, 40, 60])
        ax.set_xlabel("seconds")
        ax.set_title(title)
        ax.grid(True, axis="x")
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()   # the y axis is shared: invert once
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, ncol=4, loc="outside upper center", handlelength=1.6,
               columnspacing=1.8)
    _save(fig, "fig_ppc_cost.pdf")
    return {"plan_pullback_cost.json": h}


def fig_rows_needed():
    """The answer to the title on every table (Section 7.3): the rows per side
    that resolve 50%, 25% and 10% of the debiased squared distance of T1, for
    the two encodings of the numeric columns, against the rows there are."""
    a, h = _load("rows_needed.json")
    b, hb = _load("benchmark_floor_laws.json")
    s, hs = _load("benchmark_sources.json")
    g, hg = _load("resolution_atlas.json")
    if a is None or b is None or s is None or g is None:
        return None
    need = {r["cell"]: r for r in a["rows"]}
    qual = set(b["summary"]["qualifying"])
    have = {t: v["complete_rows"] for t, v in s["sources"].items()}
    fr = ["0.5", "0.25", "0.1"]
    tables = sorted({t.split(":")[0] for t in need if t.endswith(":E1r")},
                    key=lambda t: need[t + ":E1r"]["rows"]["0.1"])
    n_min = min(c["n_per_side"] for c in g["cells"])
    n_max = max(c["n_per_side"] for c in g["cells"])
    edge, x_lo, x_hi = 205.0, 178.0, 5.5e6     # edge: where "fewer than n_min" is drawn
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 3.75), layout="constrained")
    ax.axvspan(n_min, n_max, color=SHADE, lw=0, zorder=0, gid="background")
    sizes = dict(zip(fr, [3.4, 4.6, 6.2]))
    for i, t in enumerate(tables):
        ax.plot([have[t]] * 2, [i - 0.40, i + 0.40], color=INK, lw=2.0, zorder=3,
                solid_capstyle="butt")
        for enc, off, col in (("E1r", -0.17, BLUE), ("E1", 0.19, ORANGE)):
            r = need[f"{t}:{enc}"]
            y = i + off
            if not r["defined"]:
                ax.text(edge, y + 0.09, "not defined", fontsize=7.0, color=MUTED, ha="left",
                        va="center", style="italic")
                continue
            v = [r["rows"][k] for k in fr]
            if v[2] >= n_min:
                ax.plot([max(v[0], edge), v[2]], [y, y], color=col, lw=1.6, alpha=0.45, zorder=2,
                        solid_capstyle="butt")
            if v[0] < n_min:
                ax.plot([edge], [y], ls="none", marker="<", ms=5.0, color=col, mec="white",
                        mew=0.5, zorder=4)
            q = f"{t}:{enc}" in qual
            for k, x in zip(fr, v):
                if x >= n_min:
                    ax.plot([x], [y], ls="none", marker="o", ms=sizes[k], zorder=4,
                            color=col if q else "white", mec="white" if q else col,
                            mew=0.6 if q else 1.1)
    ax.set_xscale("log")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(len(tables) - 0.45, -0.55)
    ax.set_yticks(range(len(tables)))
    ax.set_yticklabels(tables, family=TT, fontsize=7.6)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_locator(FixedLocator([edge, 1e3, 1e4, 1e5, 1e6]))
    ax.set_xticklabels([rf"$<{n_min}$"] + [_n(v) for v in (1e3, 1e4, 1e5, 1e6)])
    ax.xaxis.set_minor_locator(FixedLocator([k * 10 ** e for e in (2, 3, 4, 5, 6)
                                             for k in range(2, 10) if k * 10 ** e > n_min]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("rows per side, real and generated")
    ax.grid(True, axis="x")
    handles = [Line2D([], [], color=BLUE, lw=1.6, alpha=0.8, label="normal scores (E1r)"),
               Line2D([], [], color=ORANGE, lw=1.6, alpha=0.8, label="standardised (E1)"),
               Line2D([], [], color=INK, lw=2.0, marker="|", ls="none", ms=9, mew=2.0,
                      label="rows of the table")]
    handles += [Line2D([], [], ls="none", marker="o", ms=sizes[k], color=MUTED, mec="white",
                       mew=0.6, label=rf"to resolve ${round(100 * float(k))}\%$") for k in fr]
    fig.legend(handles=handles, ncol=6, loc="outside upper center", handlelength=1.3,
               columnspacing=1.15, handletextpad=0.4)
    _save(fig, "fig_rows_needed.pdf")
    return {"rows_needed.json": h, "benchmark_floor_laws.json": hb,
            "benchmark_sources.json": hs, "resolution_atlas.json": hg}


def fig_two_steps():
    """The two steps of the design on the sixteen cells of the two studies
    (Section 8.3): (a) the spread at n0 taken from two samples of T1, and the
    extrapolation in n, both as ratios of what was observed to what was
    predicted; (b) the error of the predicted power with the pilot on real
    data and with ten replicates of the trained models."""
    a, h = _load("trained_generators_more.json")
    if a is None:
        return None
    groups = [("original", "first study"), ("numeric", "further tables"),
              ("mixed_E2oh", "all columns, standardised"),
              ("mixed_E2roh", "all columns, normal scores")]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 4.05), sharey=True,
                                 layout="constrained", gridspec_kw={"width_ratios": [1.45, 1.0]})
    ys, labels, heads, y = [], [], [], 0.0
    for key, title in groups:
        heads.append((y, title))
        y += 0.95
        for o in [o for o in a["outcomes"] if o["group"] == key]:
            d, e = o["decomposition"], o["power_error"]
            u, w = y - 0.15, y + 0.17
            ax.plot([1.0, d["proxy"]], [u, u], color=ORANGE, lw=1.6, alpha=0.4, zorder=2)
            ax.plot([d["proxy"]], [u], ls="none", marker="o", ms=5.6, color=ORANGE, mec="white",
                    mew=0.6, zorder=4)
            ax.plot([1.0, d["extrapolation"]], [w, w], color=BLUE, lw=1.6, alpha=0.4, zorder=2)
            ax.plot([d["extrapolation"]], [w], ls="none", marker="D", ms=4.6, color=BLUE,
                    mec="white", mew=0.6, zorder=5)
            for v, yy, col in ((e["pilot_T1"], u, ORANGE), (e["potentials_10"], w, AQUA)):
                bx.plot([0, v], [yy, yy], color=col, lw=1.6, alpha=0.4, zorder=2)
            bx.plot([e["pilot_T1"]], [u], ls="none", marker="o", ms=5.6, color=ORANGE,
                    mec="white", mew=0.6, zorder=3)
            bx.plot([e["potentials_10"]], [w], ls="none", marker="s", ms=5.0, color=AQUA,
                    mec="white", mew=0.6, zorder=4)
            ys.append(y)
            labels.append(o["cell"])
            y += 1.0
        y += 0.25
    ext = [o["decomposition"]["extrapolation"] for o in a["outcomes"]]
    ax.axvspan(min(ext), max(ext), color=BLUE, alpha=0.12, lw=0, zorder=0, gid="background")
    ax.axvline(1.0, color=INK, lw=0.75, ls=(0, (4, 2)), zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(0.085, 19)
    ax.xaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2, 5, 10]))
    ax.set_xticklabels(["0.1", "0.2", "0.5", "1", "2", "5", "10"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("observed / predicted spread (above 1: too few rows)")
    ax.set_title("(a) the two steps of the design")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, family=TT, fontsize=7.2)
    ax.set_ylim(y - 0.55, -0.55)
    bx.set_xlim(0, 0.5)
    bx.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    bx.set_xticklabels(["0", "0.1", "0.2", "0.3", "0.4", "0.5"])
    bx.set_xlabel("mean absolute error of the power")
    bx.set_title("(b) the error of the predicted power")
    for z in (ax, bx):
        z.grid(True, axis="x")
        z.tick_params(axis="y", length=0)
    for yy, title in heads:
        ax.text(0.092, yy, title, fontsize=7.6, style="italic", color=MUTED, ha="left",
                va="center", bbox=None)
    handles = [Line2D([], [], ls="none", marker="o", ms=5.6, color=ORANGE, mec="white", mew=0.6,
                      label="pilot on real data"),
               Line2D([], [], ls="none", marker="D", ms=4.6, color=BLUE, mec="white", mew=0.6,
                      label=r"extrapolation by $n^{-1/2}$"),
               Line2D([], [], ls="none", marker="s", ms=5.0, color=AQUA, mec="white", mew=0.6,
                      label="pilot on the trained models")]
    fig.legend(handles=handles, ncol=3, loc="outside upper center", handlelength=1.0)
    _save(fig, "fig_two_steps.pdf")
    return {"trained_generators_more.json": h}


def fig_corrected_distance():
    """The corrected distance where the truth is known (Section 3.5): the
    error of the plug-in distance and of its two corrections, in percent of
    the exact squared distance, on the scalar-affine family and off it."""
    a, h = _load("debiasing_known_truth.json")
    if a is None:
        return None
    cases = {c["case"]: c for c in a["cases"]}
    show = [("dilation", "(a) dilation, on the family"), ("independent", "(b) independent columns"),
            ("reverse", "(c) the same pair, reversed"), ("low rank", "(d) law on a plane")]
    fig, axes = plt.subplots(1, 4, figsize=(TEXTWIDTH, 2.45), sharey=True, layout="constrained")
    series = [("plug-in $D^2$", BLUE, "o", "-", lambda r: (r["bias"], r["d2_se"])),
              ("geometric correction", AQUA, "D", "-",
               lambda r: (r["theta_minus_w2"], r["theta_minus_w2_se"])),
              ("arithmetic correction", ORANGE, "^", (0, (4, 1.5)),
               lambda r: (r["arith_minus_w2"], r["arith_minus_w2_se"]))]
    for ax, (key, title) in zip(axes, show):
        c = cases[key]
        n = [r["n"] for r in c["rows"]]
        ax.axhline(0, color=INK, lw=0.75, ls=(0, (4, 2)), zorder=1)
        for lab, col, mk, ls, f in series:
            v = np.array([f(r) for r in c["rows"]]) * 100 / c["w2sq"]
            ax.fill_between(n, v[:, 0] - 1.96 * v[:, 1], v[:, 0] + 1.96 * v[:, 1], color=col,
                            alpha=0.16, lw=0, zorder=2, gid="background")
            ax.plot(n, v[:, 0], color=col, ls=ls, marker=mk, ms=4.2, mec="white", mew=0.5,
                    lw=1.3, label=lab, zorder=3)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([n[0], n[2], n[-1]]))
        ax.xaxis.set_minor_locator(FixedLocator([n[1], n[3]]))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticklabels([_n(v) for v in (n[0], n[2], n[-1])])
        ax.set_xlim(n[0] / 1.3, n[-1] * 1.3)
        ax.set_title(title, fontsize=8.0)
        ax.grid(True)
    axes[0].set_ylim(-27, 50)
    axes[0].set_yticks([-20, 0, 20, 40])
    axes[0].set_yticklabels([r"$-20$", r"$0$", r"$20$", r"$40$"])
    axes[0].set_ylabel(r"error (% of $W_2^2$)")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="outside upper center",
               handlelength=2.4)
    _row_xlabel(fig, axes, "$n$ per side")
    _save(fig, "fig_corrected_distance.pdf")
    return {"debiasing_known_truth.json": h}


def fig_unequal():
    """More generated than real rows (Section 5.3, Theorem 2): (a) the mean of
    D^2 falls with K for every trained model; (b) the spread of the paired
    difference, observed against predicted; (c) the saving in real rows S(K)
    over the pairs of trained models, median and deciles."""
    a, h = _load("unbalanced_design.json")
    if a is None:
        return None
    ks = a["protocol"]["ks"]
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.6), layout="constrained")
    style = dict(zip([c["tag"] for c in a["cells"]], CELL_STYLES))
    for c in a["cells"]:
        for m, d in zip(c["models"], c["mean_d2"]):
            g = m[0] if isinstance(m, list) else m
            name, col, mk = CLASSES[g]
            ax.plot(ks, 100 * np.array(d) / d[0], color=col, marker=mk, ms=4.0, mec="white",
                    mew=0.5, lw=1.1, ls=style[c["tag"]], zorder=3)
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(ks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlim(0.88, 4.6)
    ax.set_ylim(81, 101)
    ax.set_yticks([85, 90, 95, 100])
    ax.set_xlabel("generated rows per real row, $K$")
    ax.set_ylabel(r"mean of $D^2$ (% of $K = 1$)")
    ax.set_title("(a) the bias falls")
    marks = dict(zip(ks[1:], [("o", "white"), ("o", None)]))
    lim = (0.46, 1.0)
    bx.plot(lim, lim, color=INK, lw=0.75, ls=(0, (4, 2)), zorder=1)
    for c in a["cells"]:
        for p in c["pairs"]:
            for i, k in enumerate(ks[1:], 1):
                filled = marks[k][1] is None
                bx.plot([p["predicted"][i]], [p["sd_over_k1"][i]], ls="none", marker="o",
                        ms=4.4, color=BLUE if filled else "white",
                        mec="white" if filled else BLUE, mew=0.6 if filled else 1.0, zorder=3)
    bx.set_xlim(*lim)
    bx.set_ylim(*lim)
    bx.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
    bx.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    bx.set_xlabel("predicted")
    bx.set_ylabel("observed", labelpad=1.5)
    bx.set_title("(b) spread relative to $K = 1$")
    bx.legend(handles=[Line2D([], [], ls="none", marker="o", ms=4.4, color="white", mec=BLUE,
                              mew=1.0, label="$K = 2$"),
                       Line2D([], [], ls="none", marker="o", ms=4.4, color=BLUE, mec="white",
                              mew=0.6, label="$K = 4$")],
              loc="upper left", handlelength=1.0)
    # S(K) = (rho + (1 - rho) / K)^{-1} decreases in the share rho, so its
    # quantiles over the pairs are its values at the quantiles of 1 / rho
    q = a["stored_saving_quantiles_10_50_90"]
    kk = np.geomspace(1, 32, 80)
    lo, med, hi = (1.0 / (1 / L + (1 - 1 / L) / kk) for L in q["limit"])
    for k in ("2", "4", "8"):
        for v, L in zip(q[k], q["limit"]):
            assert abs(v - 1.0 / (1 / L + (1 - 1 / L) / int(k))) < 5e-3, (k, v, L)
    cx.fill_between(kk, lo, hi, color=BLUE, alpha=0.15, lw=0, zorder=1, gid="background")
    cx.plot(kk, med, color=BLUE, lw=1.7, zorder=3)
    cx.plot([2, 4, 8], [q[k][1] for k in ("2", "4", "8")], ls="none", marker="o", ms=4.8,
            color=BLUE, mec="white", mew=0.6, zorder=4)
    cx.axhline(q["limit"][1], color=INK, lw=0.75, ls=(0, (4, 2)), zorder=2)
    cx.text(1.08, q["limit"][1] + 0.07, r"limit $1/\varrho$", fontsize=7.6, va="bottom",
            ha="left")
    cx.annotate(f"{q['4'][1]:.2f}", xy=(4, q["4"][1]), xytext=(3, -4.5),
                textcoords="offset points", fontsize=7.6, ha="left", va="top")
    cx.text(29, 3.05, r"central $80\%$ of pairs", fontsize=7.4, color=MUTED, style="italic", ha="right",
            va="center")
    cx.set_xscale("log", base=2)
    cx.xaxis.set_major_locator(FixedLocator([1, 2, 4, 8, 16, 32]))
    cx.set_xticklabels(["1", "2", "4", "8", "16", "32"])
    cx.set_xlim(0.95, 32)
    cx.set_ylim(1, 4.6)
    cx.set_yticks([1, 2, 3, 4])
    cx.set_xlabel("generated rows per real row, $K$")
    cx.set_ylabel("saving in real rows $S(K)$", labelpad=2.5)
    cx.set_title("(c) the saving")
    for z in (ax, bx, cx):
        z.grid(True)
    handles = [Line2D([], [], color=c, marker=m, ms=4.2, mec="white", mew=0.5, lw=1.1, label=n)
               for n, c, m in CLASSES.values()]
    handles += [Line2D([], [], color=MUTED, lw=1.1, ls=ls, label=t.split(":")[0])
                for t, ls in style.items()]
    lg = fig.legend(handles=handles, ncol=7, loc="outside upper center", handlelength=1.75,
                    columnspacing=1.0, handletextpad=0.4)
    for t in lg.get_texts()[4:]:
        t.set_family(TT)
        t.set_fontsize(7.0)
    _save(fig, "fig_unequal.pdf")
    return {"unbalanced_design.json": h}


def fig_variance():
    """The variance at every sample size (Section 3.9, Theorem 1): (a) the
    spread of D^2 between two samples of one law against n, relative to its
    value at the smallest size; (b) the bound of the theorem and the plug-in
    variance of the limit theorem over the variance, at every size."""
    a, h = _load("variance_bound.json")
    if a is None:
        return None
    ns = a["protocol"]["order_ns"]
    order = {o["case"]: o for o in a["order"]}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.95), layout="constrained",
                                 gridspec_kw={"width_ratios": [1.0, 1.18]})
    x = np.array(ns, float)
    cubes = [("cube1", SEQ[5], "o"), ("cube3", SEQ[4], "s"), ("cube5", SEQ[3], "^"),
             ("cube8", SEQ[1], "D")]
    for slope in (-0.5, -1.0):
        ax.plot(x, (x / x[0]) ** slope, color=INK, lw=0.75, ls=(0, (4, 2)), zorder=1)
    for key, col, mk in cubes + [("bits4", ORANGE, "P")]:
        sd = np.array(order[key]["sd"])
        ax.plot(x, sd / sd[0], color=col, marker=mk, ms=4.6, mec="white", mew=0.6, lw=1.3,
                zorder=3, label=(f"cube, $p = {order[key]['d']}$" if key != "bits4"
                                 else "four fair bits"))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ns))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([_n(n) for n in ns])
    ax.set_xlim(ns[0] / 1.12, ns[-1] * 1.12)
    ax.set_ylim(0.045, 1.15)
    ax.yaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.5, 1.0]))
    ax.set_yticklabels(["0.05", "0.1", "0.2", "0.5", "1"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("$n$ per side")
    ax.set_ylabel(rf"$\sigma_0(n)\,/\,\sigma_0({ns[0]})$")
    ax.set_title(r"(a) the spread for $Q = P$")
    ax.text(520, 0.42, r"$n^{-1/2}$", fontsize=7.8, ha="left", va="bottom")
    ax.text(300, 0.155, r"$n^{-1}$", fontsize=7.8, ha="right", va="top")
    ax.legend(loc="lower left", handlelength=2.0)
    ax.grid(True, which="major")
    names = [("cube1", "cube, $p = 1$"), ("cube2", "cube, $p = 2$"), ("cube3", "cube, $p = 3$"),
             ("cube5", "cube, $p = 5$"), ("cube8", "cube, $p = 8$"), ("gauss5", "Gaussian, $p = 5$"),
             ("bits4", "four fair bits"), ("cube3_shift", "cube, translated"),
             ("gauss5_scale", "Gaussian, dilated"), ("bits4_bias", "four bits, biased")]
    yt = []
    for i, (key, name) in enumerate(names):
        y = i + (0.55 if i >= 7 else 0.0)
        yt.append(y)
        rr = sorted([r for r in a["bound"] if r["case"] == key], key=lambda r: r["n"])
        for field, col, mk, off in (("bound_over_var", BLUE, "o", -0.17),
                                    ("plugin_over_var", ORANGE, "D", 0.17)):
            v = [r[field] for r in rr]
            bx.plot([min(v), max(v)], [y + off] * 2, color=col, lw=1.2, alpha=0.5, zorder=2)
            bx.plot(v, [y + off] * len(v), ls="none", marker=mk, ms=3.9, color=col, mec="white",
                    mew=0.5, zorder=3)
    bx.axvline(1.0, color=INK, lw=0.75, ls=(0, (4, 2)), zorder=1)
    bx.axhline(6.78, color=EDGE, lw=0.7)
    bx.set_yticks(yt)
    bx.set_yticklabels([n for _, n in names], fontsize=7.6)
    bx.set_ylim(yt[-1] + 0.6, -0.6)
    bx.set_xlim(0.7, 5.0)
    bx.set_xticks([1, 2, 3, 4, 5])
    bx.set_xlabel(r"multiple of $\mathrm{Var}\,D^2$")
    bx.set_title("(b) the bound over the variance")
    bx.tick_params(axis="y", length=0)
    bx.grid(True, axis="x")
    bx.text(4.93, 0.62, r"$Q = P$", fontsize=7.6, color=MUTED, ha="right", va="center")
    bx.text(4.93, 7.55, r"$Q \neq P$", fontsize=7.6, color=MUTED, ha="right", va="center")
    bx.legend(handles=[Line2D([], [], ls="none", marker="o", ms=4.4, color=BLUE, mec="white",
                              mew=0.5, label="bound of Theorem 1"),
                       Line2D([], [], ls="none", marker="D", ms=4.2, color=ORANGE, mec="white",
                              mew=0.5, label="limit theorem")],
              loc="lower right", handlelength=1.0)
    _save(fig, "fig_variance.pdf")
    return {"variance_bound.json": h}


FIGURES = (fig_overview, fig_affine, fig_corrected_distance, fig_variance, fig_statistics,
           fig_unequal, fig_resolution_atlas, fig_rows_needed, fig_trained_generators,
           fig_two_steps, fig_prescription, fig_statistical_term, fig_ppc_cost)


def main(only=()):
    """Draw every figure, or the figures named on the command line."""
    path = os.path.join(RES, "figures_manifest.json")
    man = {}
    if only:
        with open(path, encoding="utf-8") as fh:
            man = json.load(fh)["figures"]
        unknown = set(only) - {fn.__name__ for fn in FIGURES}
        if unknown:
            raise SystemExit(f"no such figure: {', '.join(sorted(unknown))}")
    for fn in FIGURES:
        if only and fn.__name__ not in only:
            continue
        name = fn.__name__ + ".pdf"
        deps = fn()
        if deps is None:
            print(f"  skip {name}: input artifact absent or incomplete")
            continue
        man[name] = {"inputs": deps}
        print(f"  wrote paper/figures/{name}")
    man = {f"{fn.__name__}.pdf": man[f"{fn.__name__}.pdf"] for fn in FIGURES
           if f"{fn.__name__}.pdf" in man}
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"_definition": ("sha256 of every artifact each manuscript "
                                   "figure is drawn from (tools/make_figures.py)"),
                   "figures": man}, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
