"""Draw every figure of the manuscript from the artifacts in results/.

    python tools/make_figures.py

Writes paper/figures/*.pdf and results/figures_manifest.json, which records
for every figure the sha256 of each artifact it is drawn from;
tests/test_manuscript.py fails when an artifact changes after its figure was
drawn.

Every figure is drawn at the text width of the manuscript (6.0 in) and
included at that width, so its type keeps the sizes set here: STIX, the
Times design of the text, and Computer Modern typewriter for the names of
tables, as in the text; numbers are grouped with thin spaces, as in the text.
Fonts are embedded as TrueType (Type 42). Categorical series use the order
blue, orange, aqua, violet, grey; ordered magnitudes use one sequential blue
ramp; every series also has its own marker or line style, so no information
is carried by colour alone. The overview (fig_overview) is a diagram whose
glyphs are schematic; its counts are read from the artifacts.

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
# the overview diagram (Section 1)

PALE, EDGE, GLYPH = "#f6f6f3", "#d5d4cf", "#a3a29d"
WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
G_PT = 6.8               # type size inside the glyphs


def _glyph_axes(fig, W, H, x, y, w, h):
    gx = fig.add_axes([x / W, y / H, w / W, h / H])
    gx.set_xticks([])
    gx.set_yticks([])
    gx.xaxis.set_minor_locator(NullLocator())
    gx.yaxis.set_minor_locator(NullLocator())
    for side in ("left", "bottom"):
        gx.spines[side].set_color(GLYPH)
        gx.spines[side].set_linewidth(0.6)
    gx.patch.set_alpha(0.0)
    return gx


def _g_floor(gx):
    # the floor is the gap between the plug-in mean and the squared distance
    n = np.logspace(0, 2.2, 160)
    w = 0.62
    top = w + 1.25 * n ** -0.55
    gx.fill_between(n, w, top, color=BLUE, alpha=0.13, lw=0, gid="background")
    gx.axhline(w, color=BLUE, lw=0.7, ls=(0, (2, 1.6)))
    gx.plot(n, top, color=BLUE, lw=1.25)
    gx.set_xscale("log")
    gx.xaxis.set_minor_locator(NullLocator())
    gx.set_xlim(1, 10 ** 2.2)
    gx.set_ylim(0, 1.92)
    gx.text(10 ** 1.25, 1.2, r"$\mathbb{E}\,D^2$", color=BLUE, fontsize=G_PT, ha="center",
            va="bottom")
    gx.text(10 ** 1.75, 0.30, r"$W_2^2$", color=BLUE, fontsize=G_PT, ha="center", va="center")
    gx.text(1.13, 0.92, r"$\varphi_2$", color=SEQ[5], fontsize=G_PT, ha="left", va="center")
    gx.set_xlabel("$n$", fontsize=G_PT, labelpad=2.0)


def _g_detect(gx):
    x = np.linspace(0, 4.2, 300)
    null = np.exp(-0.5 * ((x - 1.15) / 0.30) ** 2)
    alt = np.exp(-0.5 * ((x - 2.70) / 0.40) ** 2)
    crit = 1.15 + 1.645 * 0.30
    gx.fill_between(x, null, color="#dcdbd6", lw=0)
    gx.plot(x, null, color=GRAY, lw=0.9)
    gx.fill_between(x[x >= crit], alt[x >= crit], color=BLUE, alpha=0.2, lw=0)
    gx.plot(x, alt, color=BLUE, lw=1.1)
    gx.plot([crit, crit], [0, 1.1], color=INK, lw=0.7)
    gx.set_xlim(0, 4.2)
    gx.set_ylim(0, 1.62)
    gx.text(1.0, 1.2, "null", color=MUTED, fontsize=G_PT, ha="center", va="bottom")
    gx.text(2.85, 1.2, "shift", color=BLUE, fontsize=G_PT, ha="center", va="bottom")
    gx.set_xlabel("$D^2$", fontsize=G_PT, labelpad=2.0)


def _g_compare(gx):
    n = np.logspace(0, 2.2, 100)
    delta, nstar = 0.2, 25.0
    gx.plot(n, n ** -0.5, color=BLUE, lw=1.25)
    gx.axhline(delta, color=ORANGE, lw=0.9, ls=(0, (3, 2)))
    gx.plot([nstar, nstar], [0.05, delta], color=INK, lw=0.6, ls=(0, (1, 1.5)))
    gx.plot([nstar], [delta], marker="o", color=INK, ms=3.0, mew=0)
    gx.set_xscale("log")
    gx.set_yscale("log")
    gx.xaxis.set_minor_locator(NullLocator())
    gx.yaxis.set_minor_locator(NullLocator())
    gx.set_xlim(1, 10 ** 2.2)
    gx.set_ylim(0.035, 1.5)
    gx.text(10 ** 1.62, 0.62, r"$\mathrm{MDD}$", color=BLUE, fontsize=G_PT, ha="center", va="center")
    gx.text(1.2, 0.115, r"$\Delta$", color=ORANGE, fontsize=G_PT, ha="left", va="center")
    gx.text(nstar / 1.25, 0.058, r"$n^*$", color=INK, fontsize=G_PT, ha="right", va="center")
    gx.set_xlabel("$n$", fontsize=G_PT, labelpad=2.0)


def _g_tests(gx):
    edges = np.linspace(0.2, 2.5, 14)
    mid = 0.5 * (edges[:-1] + edges[1:])
    h = np.exp(-0.5 * ((mid - 1.1) / 0.38) ** 2)
    gx.bar(mid, h, width=(edges[1] - edges[0]) * 0.84, color="#dcdbd6", edgecolor=GRAY, lw=0.35)
    gx.plot([3.25, 3.25], [0, 1.12], color=BLUE, lw=1.4)
    gx.set_xlim(0, 4.6)
    gx.set_ylim(0, 1.62)
    gx.text(1.1, 1.2, "null", color=MUTED, fontsize=G_PT, ha="center", va="bottom")
    gx.text(3.55, 0.06, "observed", color=BLUE, fontsize=G_PT, rotation=90, ha="left", va="bottom")
    gx.set_xlabel("statistic", fontsize=G_PT, labelpad=2.0)


def _g_close(gx):
    gx.plot([0, 0.58], [0.52, 0.52], color=BLUE, lw=3.0, solid_capstyle="butt")
    gx.plot([0.58, 0.58], [0.38, 0.66], color=BLUE, lw=1.0)
    gx.plot([0.29], [0.52], marker="o", color="white", mec=BLUE, ms=3.6, mew=1.0)
    gx.plot([0.86, 0.86], [0, 1.12], color=ORANGE, lw=0.9, ls=(0, (3, 2)))
    gx.set_xlim(0, 1.05)
    gx.set_ylim(0, 1.62)
    gx.text(0.58, 0.82, "bound", color=BLUE, fontsize=G_PT, ha="right", va="bottom")
    gx.text(0.86, 1.2, r"$\delta_0$", color=ORANGE, fontsize=G_PT, ha="center", va="bottom")
    gx.set_xlabel("$W_2(P, Q)$", fontsize=G_PT, labelpad=2.0)


def _g_rows(gx):
    """Real rows needed at K = 1, 2, 4 and 8 generated rows per real row, for a
    reference share of 0.45 (schematic): 1 / S(K) of Theorem 2."""
    rho, Ks = 0.45, (1, 2, 4, 8)
    h = [rho + (1 - rho) / K for K in Ks]
    gx.bar(range(4), h, width=0.62, color=[GRAY, BLUE, BLUE, BLUE],
           alpha=0.85, linewidth=0)
    gx.axhline(rho, color=INK, lw=0.7, ls=(0, (3, 2)))
    gx.set_xlim(-0.6, 3.6)
    gx.set_ylim(0, 1.25)
    gx.set_xlabel("$K$", fontsize=G_PT, labelpad=2.0)


def fig_overview():
    """The system of the paper: a design step on real data alone, the
    evaluation of generated samples, and the gain from more generated than
    real rows, over the evidence that supports them."""
    b, hb = _load("benchmark_floor_laws.json")
    t, ht = _load("trained_generators.json")
    m, hm = _load("trained_generators_more.json")
    if b is None or t is None or m is None:
        return None
    recs = b["records"]
    n_tables = len({r["source"] for r in recs})
    n_enc = len({r["dataset"].split(":")[1] for r in recs})
    P = t["protocol"]
    n_classes, n_seeds = len(P["generators"]["list"]), len(P["seeds"])
    more = len({x["tag"].split(":")[0] + (":E1" if x["tag"].endswith(":E1") else ":mixed")
                for x in m["training"]})             # one set of models per mixed table
    n_models = n_classes * n_seeds * (len(P["cells"]) + more)

    W, H = TEXTWIDTH, 3.43
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1], gid="canvas")
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    x0, gap, ch = 0.41, 0.21, 1.15
    cw = (W - x0 - 2 * gap - 0.02) / 3
    xs = [x0 + i * (cw + gap) for i in range(3)]
    y_design, y_eval, y_evid, h_evid = 2.26, 0.765, 0.02, 0.52
    gw, gh, gdx, gdy = 0.55, 0.55, 0.12, 0.25          # glyph box within a card
    tx, lh, card_pt = gdx + gw + 0.12, 0.158, 7.3      # text block within a card
    rows = [
        (y_design, BLUE, "design", "real data only", [
            ("Resolution floor", _g_floor,
             ["bias of the plug-in", "squared distance,", r"floor law in $n$"]),
            ("Detection limit", _g_detect,
             ["minimum detectable", r"shift $\mathrm{MDS}(n)$ from",
              r"$\hat\sigma_0$ and the spread"]),
            ("Comparison limit", _g_compare,
             ["paired difference", "of two generators:", r"$\mathrm{MDD}(n)$, $n^*(\Delta)$"]),
        ]),
        (y_eval, ORANGE, "evaluation", "generated samples", [
            ("Exact tests", _g_tests,
             ["permutation test", "of equality of laws;", "copying test"]),
            ("Closeness and skill", _g_close,
             [r"equivalence at $\delta_0$,", r"upper bound for $W_2$;", "skill against T0–T2"]),
            ("More generated rows", _g_rows,
             ["$K$ per real row:", "lower bias, fewer", "real rows needed"]),
        ]),
    ]
    inside = []          # (text, card left, card right, card bottom, card top)
    for y0, accent, name, sub, cards in rows:
        ax.plot([0.335, 0.335], [y0 + 0.06, y0 + ch - 0.06], color=accent, lw=2.2,
                solid_capstyle="round")
        ax.text(0.215, y0 + ch / 2, name, rotation=90, ha="center", va="center",
                fontsize=8.5, fontweight="bold")
        ax.text(0.075, y0 + ch / 2, sub, rotation=90, ha="center", va="center",
                fontsize=7.0, color=MUTED)
        for i, (title, glyph, lines) in enumerate(cards):
            x = xs[i]
            ax.add_patch(FancyBboxPatch((x, y0), cw, ch, boxstyle="round,pad=0,rounding_size=0.07",
                                        fc=PALE, ec=EDGE, lw=0.7, gid="container"))
            ax.plot([x + gdx, x + gdx + 0.27], [y0 + ch - 0.105, y0 + ch - 0.105], color=accent,
                    lw=1.6, solid_capstyle="round")
            inside.append((ax.text(x + gdx, y0 + ch - 0.25, title, fontsize=8.5,
                                   fontweight="bold", va="center"), x, x + cw, y0, y0 + ch))
            gx = _glyph_axes(fig, W, H, x + gdx, y0 + gdy, gw, gh)
            glyph(gx)
            gx.tick_params(which="both", bottom=False, left=False, labelbottom=False,
                           labelleft=False)
            yc = y0 + gdy + gh / 2
            for k, line in enumerate(lines):
                inside.append((ax.text(x + tx, yc + lh * (1 - k), line, fontsize=card_pt,
                                       color="#2b2a27", va="center"), x, x + cw, y0, y0 + ch))
            if i < 2:
                ax.annotate("", xy=(x + cw + gap - 0.035, y0 + ch / 2),
                            xytext=(x + cw + 0.035, y0 + ch / 2),
                            arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.8,
                                            mutation_scale=7.5, shrinkA=0, shrinkB=0))
    # the design fixes the evaluation in advance
    xa = xs[0] + gdx + gw / 2
    ax.annotate("", xy=(xa, y_eval + ch + 0.035), xytext=(xa, y_design - 0.035),
                arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.8, mutation_scale=7.5,
                                shrinkA=0, shrinkB=0))
    ax.text(xa + 0.10, (y_eval + ch + y_design) / 2,
            r"fixes $\alpha$, $1-\beta$, $\delta_0$ and a first $n$ before any model is trained",
            fontsize=7.3, color=MUTED, va="center", style="italic")
    # the evidence
    ax.plot([0.335, 0.335], [y_evid + 0.06, y_evid + h_evid - 0.06], color=AQUA, lw=2.2,
            solid_capstyle="round")
    ax.text(0.215, y_evid + h_evid / 2, "evidence", rotation=90, ha="center", va="center",
            fontsize=8.5, fontweight="bold")
    span = W - x0 - 0.02
    ax.add_patch(FancyBboxPatch((x0, y_evid), span, h_evid, boxstyle="round,pad=0,rounding_size=0.07",
                                fc="white", ec=EDGE, lw=0.7, gid="container"))
    items = [(f"{n_tables} public tables, {n_enc} encodings", "pre-specified protocol"),
             (f"{n_models} trained generators",
              f"{WORDS[n_classes]} model classes, {WORDS[n_seeds]} seeds"),
             ("machine-checked proofs", "Lean 4 and Mathlib")]
    for i, (main_line, sub_line) in enumerate(items):
        cx = x0 + span / 3 * (i + 0.5)
        ax.text(cx, y_evid + h_evid / 2 + 0.085, main_line, fontsize=7.6, ha="center",
                va="center", fontweight="bold")
        ax.text(cx, y_evid + h_evid / 2 - 0.105, sub_line, fontsize=7.0, color=MUTED,
                ha="center", va="center")
        if i:
            ax.plot([x0 + span / 3 * i] * 2, [y_evid + 0.11, y_evid + h_evid - 0.11],
                    color=EDGE, lw=0.7)
    # every card's text stays inside its card
    fig.canvas.draw()
    inv = ax.transData.inverted()
    for txt, left, right, bottom, top in inside:
        (a0, b0), (a1, b1) = inv.transform(txt.get_window_extent())
        if a0 < left + 0.06 or a1 > right - 0.06 or b0 < bottom + 0.04 or b1 > top - 0.04:
            raise ValueError(f"overview: {txt.get_text()!r} overflows its card")
    _save(fig, "fig_overview.pdf")
    return {"benchmark_floor_laws.json": hb, "trained_generators.json": ht,
            "trained_generators_more.json": hm}


# --------------------------------------------------------------------------
# data figures

def fig_affine():
    """E D^2 / phi2 over the dilation family: measured against
    lam + (1 - lam)^2 tau^2 / phi2, with the minimiser lam*."""
    a, h = _load("affine_moments.json")
    if a is None:
        return None
    laws = [("corr_gaussian", "correlated Gaussian"), ("copula", "Gaussian copula"),
            ("t5", r"Student-$t_5$ marginals")]
    ns = sorted({c["n"] for c in a["cells"]})
    cols = dict(zip(ns, [SEQ[1], SEQ[3], SEQ[5]]))
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.08), sharey=True, layout="constrained")
    lam = np.linspace(0.45, 1.25, 321)
    y_lo, y_hi = 0.75, 2.6
    for ax, (law, title) in zip(axes, laws):
        ax.axhline(1.0, color=GRAY, ls=(0, (4, 2)), lw=0.7, zorder=1)
        for c in sorted([c for c in a["cells"] if c["law"] == law], key=lambda c: c["n"]):
            col = cols[c["n"]]
            r2 = c["tau2"] / c["phi2"]
            ax.plot(lam, lam + (1 - lam) ** 2 * r2, color=col, lw=1.1, zorder=2)
            pts = sorted((r["lam"], r["mean_d2"] / c["phi2"]) for r in c["rows"]
                         if r["v_norm"] == 0.0)
            ax.plot(*zip(*pts), ls="none", marker="o", ms=3.9, color=col, mec="white",
                    mew=0.5, zorder=4, label=rf"$n = {_num(c['n'])}$")
            ls_, m_ = c["lam_star_pred"], c["mean_d2_at_lam_star"] / c["phi2"]
            ax.plot([ls_, ls_], [y_lo, m_], color=col, lw=0.8, ls=(0, (1, 1.3)), zorder=3)
            ax.plot([ls_], [m_], ls="none", marker="o", ms=2.3, mew=0, color=INK, zorder=5)
        ax.set_title(title)
        ax.set_xlim(0.45, 1.25)
        ax.set_xticks([0.6, 0.8, 1.0, 1.2])
        ax.set_ylim(y_lo, y_hi)
        ax.set_yticks([1.0, 1.5, 2.0, 2.5])
        ax.grid(True)
    axes[0].set_ylabel(r"$\mathbb{E}\,D^2 / \varphi_2(n)$")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], color=GRAY, lw=0.8, ls=(0, (1, 1.3)), marker="o", ms=2.3,
                          mew=0, mfc=INK, mec=INK))
    labels.append(r"minimum, at $\lambda^*$")
    axes[0].legend(handles, labels, loc="upper right", handlelength=1.6)
    _row_xlabel(fig, axes, r"dilation factor $\lambda$")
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
    stats = [("w2sq", r"$D^2$", BLUE, "o", "-"),
             ("sinkhorn", "Sinkhorn divergence", AQUA, "s", "-"),
             ("sliced_w2", r"sliced $W_2$", ORANGE, "^", (0, (4, 1.5))),
             ("energy_u", "energy distance", VIOLET, "D", (0, (3, 1, 1, 1))),
             ("mmd2_u", "squared MMD", GRAY, "v", (0, (1, 1.2))),
             ("c2st", "classifier test", INK, "P", (0, (5, 1.5, 1, 1.5))),
             ("mmdagg", "MMDAgg", GOLD, "X", (0, (2, 1)))]
    syn = [r for r in a["rows"] if r["kind"] == "synthetic"]
    null = [r for r in syn if r["name"] == "null"][0]
    fams = [("translation", "(a) translation"), ("contraction", "(b) contraction"),
            ("shrinkage", "(c) dependence")]
    fig, axes = plt.subplots(1, 4, figsize=(TEXTWIDTH, 2.55), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.24]})
    for ax, (fam, title) in zip(axes[:3], fams):
        rows = [null] + sorted([r for r in syn if r["name"] == fam], key=lambda r: r["value"])
        x = [r["value"] for r in rows]
        ax.axhline(0.05, color=GRAY, lw=0.6, ls=(0, (2, 2)), zorder=1)
        for key, lab, c, m, ls in stats:
            ax.plot(x, [r["power"][key] for r in rows], color=c, marker=m, ls=ls, lw=1.1,
                    ms=3.5, mec="white", mew=0.4, label=lab, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{v:g}" for v in x])
        ax.set_xlim(x[0] - 0.12, x[-1] + 0.12)
        ax.set_xlabel(r"$W_2(P,Q)\,/\,\mathrm{MDS}$")
        ax.set_title(title)
        ax.grid(True)
    for ax in axes:
        ax.set_ylim(-0.04, 1.05)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axes[0].set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
    axes[0].set_ylabel("power")
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)
    # the Gaussian reference T2 on the two benchmark tables
    bx = axes[3]
    t2 = [r for r in a["rows"] if r["kind"] == "table" and r["name"].endswith("|T2")]
    tables = sorted({r["name"].split(":")[0] for r in t2}, key=lambda s: (-len(s), s))
    ns = sorted({int(r["value"]) for r in t2})
    step = 0.13
    pos, ticks, labels = 0.0, [], []
    bx.axhline(0.05, color=GRAY, lw=0.6, ls=(0, (2, 2)), zorder=1)
    for tab in tables:
        for n in ns:
            r = [r for r in t2 if r["name"].split(":")[0] == tab and int(r["value"]) == n][0]
            for j, (key, lab, c, m, ls) in enumerate(stats):
                bx.plot([pos + (j - 3) * step], [r["power"][key]], color=c, marker=m, ms=3.5,
                        mec="white", mew=0.4, ls="none", zorder=3)
            ticks.append(pos)
            labels.append(f"{n}")
            pos += 1.0
        pos += 0.45
    bx.set_xticks(ticks)
    bx.set_xticklabels(labels)
    bx.set_xlim(ticks[0] - 0.62, ticks[-1] + 0.62)
    bx.set_title("(d) reference T2")
    bx.grid(True, axis="y")
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, ncol=4, loc="outside upper center", handlelength=2.6,
               columnspacing=1.7)
    r = _freeze(fig)
    # the table names stand where the other panels have their axis label
    lab = axes[0].xaxis.label.get_window_extent(r)
    y_lab = bx.transAxes.inverted().transform((0, 0.5 * (lab.y0 + lab.y1)))[1]
    for k, tab in enumerate(tables):
        cx = 0.5 * (ticks[2 * k] + ticks[2 * k + 1])
        bx.text(cx, y_lab, tab, transform=bx.get_xaxis_transform(), ha="center",
                va="center", fontsize=7.5, family=TT, gid="outside-ok")
    _save(fig, "fig_statistics.pdf")
    return {"statistic_comparison.json": h, "statistic_baselines.json": hb}


def fig_resolution_atlas():
    a, h = _load("resolution_atlas.json")
    b, hb = _load("benchmark_floor_laws.json")
    if a is None or b is None:
        return None
    qual = set(b["summary"]["qualifying"])
    encs = ["E1", "E1r", "E2", "E2oh"]
    ns = sorted({c["n_per_side"] for c in a["cells"]})
    fig, axes = plt.subplots(1, 4, figsize=(TEXTWIDTH, 1.95), sharey=True, sharex=True,
                             layout="constrained")
    for ax, e in zip(axes, encs):
        tables = sorted({c["table"] for c in a["cells"] if c["table"].endswith(":" + e)},
                        key=lambda t: (t in qual, t))       # qualifying cells on top
        for t in tables:
            cs = sorted([c for c in a["cells"] if c["table"] == t], key=lambda c: c["n_per_side"])
            n = [c["n_per_side"] for c in cs]
            r = [max(c["rho2"], 1e-3) for c in cs]
            if t in qual:
                ax.plot(n, r, color=BLUE, lw=1.0, marker="o", ms=3.0, mec="white", mew=0.4,
                        zorder=3)
            else:
                ax.plot(n, r, color="#a9a8a3", lw=0.75, zorder=2)
        ax.axhline(1.0, color=INK, ls=(0, (4, 2)), lw=0.75, zorder=4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(e)
        ax.grid(True, which="major")
    ax = axes[0]
    ax.set_xlim(ns[0] / 1.3, ns[-1] * 1.3)
    ax.xaxis.set_major_locator(FixedLocator([ns[0], ns[2], ns[4]]))
    ax.xaxis.set_minor_locator(FixedLocator([ns[1], ns[3]]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticklabels([_n(v) for v in (ns[0], ns[2], ns[4])])
    ax.set_ylim(0.012, 400)
    ax.yaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100]))
    ax.set_yticklabels(["0.1", "1", "10", "100"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel(r"$\rho^2(n)$")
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
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 3.2), layout="constrained",
                                 gridspec_kw={"width_ratios": [1.0, 1.12]})

    # (a) the law and the measurements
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
        ax.plot(x_in, fit(x_in), color=cols[t], lw=1.0, zorder=2)
        ax.plot(x_out, fit(x_out), color=cols[t], lw=1.0, ls=(0, (3, 2)), zorder=2)
        ax.plot(ng, rec["floors"], ls="none", marker=marks[t], mfc="white", mew=0.8,
                color=cols[t], ms=3.5, zorder=3)
        pts += [(t, s["n"], s["d"]) for s in solves if s["tag"] == t]
    ys = sorted([d for _, _, d in pts] + [f for t in cells for f in recs[t]["floors"]])
    y_hi = 1.45 * max(y for y in ys if y < 50 * np.median(ys))
    y_lo = 0.78 * min(ys)
    off = [(t, n, d) for t, n, d in pts if d > y_hi]
    for t, n, d in pts:
        if d <= y_hi:
            ax.plot([n], [d], ls="none", marker=marks[t], color=cols[t], ms=3.5, mec="white",
                    mew=0.35, zorder=4)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ns_all = sorted({int(v) for t in cells for v in recs[t]["n_grid"]} | {r["n"] for r in rows})
    x_right = ns_all[-1] * 1.45
    ax.set_xlim(ns_all[0] / 1.35, x_right)
    ax.set_ylim(y_lo, y_hi)
    ax.axvspan(gmax * 2 ** 0.5, x_right, color=SHADE, lw=0, zorder=0, gid="background")
    ax.text(np.sqrt(gmax * 2 ** 0.5 * x_right), 1.1, "beyond\nthe grid", fontsize=7,
            color=MUTED, ha="center", va="center", style="italic", linespacing=1.05)
    for t, n, d in off:      # a replicate above the axis: an arrow at its size, with its value
        ax.annotate("", xy=(n, y_hi), xytext=(n, y_hi / 1.6),
                    arrowprops=dict(arrowstyle="-|>", color=cols[t], lw=0.8, mutation_scale=7,
                                    shrinkA=0, shrinkB=0))
        ax.text(n / 1.12, y_hi / 1.27, _n(round(d)), ha="right", va="center", fontsize=7.5,
                color=cols[t])
    major = [ns_all[0], 1000, gmax, ns_all[-1]]
    ax.xaxis.set_major_locator(FixedLocator(major))
    # a minor tick at every other size, except one that would double a major tick
    ax.xaxis.set_minor_locator(FixedLocator(
        [v for v in ns_all if min(abs(np.log2(v / m)) for m in major) > 0.1]))
    ax.set_xticklabels([_n(v) for v in major])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    yt = [v for v in (0.5, 1, 2, 5) if y_lo <= v <= y_hi]
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.set_yticklabels([f"{v:g}" for v in yt])
    ax.set_xlabel("$n$ per side")
    ax.set_ylabel(r"floor $\varphi(n)$")
    ax.set_title("(a) the law on and beyond its grid")
    ax.grid(True, axis="y", which="major")
    handles = [Line2D([], [], ls="none", marker=marks[t], color=cols[t], ms=4.0, label=t)
               for t in cells]
    lg = ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2,
                   prop={"family": TT, "size": 7}, handletextpad=0.2, columnspacing=1.2)
    lg.set_gid("outside-ok")

    # (b) intervals in units of the size at which the floor was measured; the
    # point prescription is the centre of its interval and is not drawn
    order = sorted(rows, key=lambda r: (not r["beyond_grid"], cells.index(r["dataset"]), r["n"]))
    n_beyond = sum(r["beyond_grid"] for r in order)
    x_lo, x_hi = 0.12, 1.7
    env_col = "#cbd8ec"
    ys_b = []
    for i, r in enumerate(order):
        y = -(i + 1.0) if r["beyond_grid"] else -(i + 2.6)   # a header row above each group
        t = r["dataset"]
        lo, hi = r["interval"][0] / r["n"], r["interval"][1] / r["n"]
        elo, ehi = r["interval_envelope"][0] / r["n"], r["interval_envelope"][1] / r["n"]
        if ehi < x_lo:   # the whole interval lies below the axis: mark it at the edge
            bx.annotate("", xy=(x_lo, y), xytext=(x_lo * 1.75, y),
                        arrowprops=dict(arrowstyle="-|>", color=cols[t], lw=1.2,
                                        mutation_scale=7, shrinkA=0, shrinkB=0))
        else:
            bx.plot([max(elo, x_lo), ehi], [y, y], color=env_col, lw=5.5,
                    solid_capstyle="butt", zorder=1)
            bx.plot([max(lo, x_lo), hi], [y, y], color=cols[t], lw=2.4,
                    solid_capstyle="butt", zorder=2)
        ys_b.append((y, t, r["n"]))
    bx.axvline(1.0, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=3)
    bx.set_xscale("log")
    bx.set_xlim(x_lo, x_hi)
    bx.xaxis.set_major_locator(FixedLocator([0.2, 0.5, 1.0]))
    bx.set_xticklabels(["0.2", "0.5", "1"])
    bx.xaxis.set_minor_formatter(NullFormatter())
    bx.set_yticks([y for y, _, _ in ys_b])
    bx.set_yticklabels([t for _, t, _ in ys_b], family=TT, fontsize=7)
    bx.tick_params(axis="y", length=0)
    bx.axhline(-(n_beyond + 0.8), color=EDGE, lw=0.7)
    for y, s in ((0.0, "beyond the grid"), (-(n_beyond + 1.6), "edge of the grid")):
        bx.text(x_lo * 1.05, y, s, ha="left", va="center", fontsize=7, color=MUTED,
                style="italic")
    y_bot = -(len(order) + 2.6) - 0.7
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
    key = [Line2D([], [], color=INK, lw=2.4, label=r"calibrated $90\%$ interval"),
           Line2D([], [], color=env_col, lw=5.5, label="specification envelope")]
    lg = bx.legend(handles=key, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1,
                   handlelength=2.2)
    lg.set_gid("outside-ok")
    _save(fig, "fig_prescription.pdf")
    return {"prescription_validation.json": h, "benchmark_floor_laws.json": hb}


def fig_trained_generators():
    a, h = _load("trained_generators.json")
    if a is None:
        return None
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.4), layout="constrained",
                                     gridspec_kw={"width_ratios": [1.0, 1.25, 1.25]})
    cal = a["summary"]["power_calibration"]

    def area(pairs):
        return 12 + 3 * np.sqrt(pairs)

    ax.plot([0, 1], [0, 1], color=GRAY, ls=(0, (4, 2)), lw=0.7, zorder=1)
    ax.scatter([c["mean_predicted"] for c in cal], [c["mean_observed"] for c in cal],
               s=[area(c["pairs"]) for c in cal], color=BLUE, edgecolor="white", lw=0.6,
               zorder=3, clip_on=False)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_box_aspect(1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("predicted power")
    ax.set_ylabel("observed rejection rate")
    ax.set_title("(a) calibration over pairs")
    ax.grid(True)
    keys = [Line2D([], [], ls="none", marker="o", color=BLUE, mec="white", mew=0.6,
                   ms=np.sqrt(area(p)), label=f"{p} pairs") for p in (100, 900)]
    ax.legend(handles=keys, loc="lower right", handletextpad=0.3, labelspacing=0.7,
              borderaxespad=0.5)
    # the copula's fit is deterministic: no training variance, nothing to plot
    gens = {"gmm": "mixture", "vae": "autoencoder", "ddpm": "diffusion"}
    marks = dict(zip(gens, ["s", "^", "D"]))
    colors = dict(zip(gens, [BLUE, ORANGE, AQUA]))
    for g, label in gens.items():
        for ci, (cell, c) in enumerate(a["cells"].items()):
            ns = sorted(int(n) for n in c["classes"][g])
            v = [c["classes"][g][str(n)]["train_over_sampling"] for n in ns]
            bx.plot(ns, v, color=colors[g], marker=marks[g], ms=3.5, mec="white", mew=0.4,
                    lw=0.9, label=label if ci == 0 else None, zorder=3)
    # linear scale: the analysis-of-variance estimate is truncated at zero,
    # which a logarithmic axis would drop
    bx.set_xscale("log")
    grid_n = sorted({int(n) for c in a["cells"].values() for n in c["classes"]["gmm"]})
    bx.xaxis.set_major_locator(FixedLocator(grid_n))
    bx.xaxis.set_minor_locator(NullLocator())
    bx.set_xticklabels([_n(n) for n in grid_n])
    bx.set_xlim(grid_n[0] / 1.15, grid_n[-1] * 1.15)
    bx.set_ylim(-0.08, None)
    bx.set_xlabel("$n$ per side")
    bx.set_ylabel("training / sampling variance")
    bx.set_title("(b) training variance")
    bx.legend(loc="upper left", handlelength=2.4)
    bx.grid(True)
    # (c) the debiased distance across sizes: change from the smallest size in
    # units of the minimum detectable difference at the largest, one line per
    # class and cell
    # colours and line styles of their own, so that they are not read as the
    # classes of panel (b)
    styles = dict(zip(a["cells"], [(VIOLET, "-"), (GRAY, (0, (4, 1.5))), (GRAY, (0, (1, 1.2)))]))
    cx.axhspan(-1, 1, color=PALE, lw=0, gid="background", zorder=0)
    for cell, c in a["cells"].items():
        cor = c["corrected"]
        color, ls = styles[cell]
        for gi, (g, v) in enumerate(cor["classes"].items()):
            ns = sorted(int(n) for n in v["debiased_mean"])
            y = [(v["debiased_mean"][str(n)] - v["debiased_mean"][str(ns[0])]) / cor["mdd_top"]
                 for n in ns]
            cx.plot(ns, y, color=color, ls=ls, lw=0.9,
                    label=cell.split(":")[0] if gi == 0 else None, zorder=3)
    cx.set_xscale("log")
    cx.xaxis.set_major_locator(FixedLocator(grid_n))
    cx.xaxis.set_minor_locator(NullLocator())
    cx.set_xticklabels([_n(n) for n in grid_n])
    cx.set_xlim(grid_n[0] / 1.15, grid_n[-1] * 1.15)
    cx.set_xlabel("$n$ per side")
    cx.set_ylabel(r"change in $\hat\delta^2$ / MDD")
    cx.set_title("(c) debiased distance")
    cx.legend(loc="upper left", handlelength=2.0)
    cx.grid(True)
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
    ax.fill_between(d, lo, hi, color=SEQ[0], alpha=0.5, lw=0, zorder=1)
    ax.plot(d, hi, color=SEQ[4], lw=1.3, zorder=2, label=r"upper end $\varphi_2(N)^{1/2}/\tau$")
    ax.plot(d, [r["S_over_tau_lower"] for r in rs], color=INK, marker="D", ms=3.4, ls="none",
            mec="white", mew=0.4, zorder=3,
            label=r"lower bound on $(\mathbb{E}\,S^2)^{1/2}/\tau$")
    ax.plot(d, lo, color=SEQ[2], lw=1.0, ls=(0, (3, 2)), zorder=2,
            label=r"lower end $\varphi(N)/(2\tau)$")
    for z in (ax, bx):
        z.set_xscale("log", base=2)
        z.xaxis.set_major_locator(FixedLocator(dims))
        z.xaxis.set_minor_locator(NullLocator())
        z.set_xticklabels([str(v) for v in dims])
        z.set_xlim(dims[0] / 1.2, dims[-1] * 1.2)
        z.set_xlabel("dimension $d$")
        z.grid(True)
    ax.set_ylabel(r"multiple of $\tau$")
    ax.set_title(rf"(a) the bracket at $N = {_num(N0)}$")
    ax.set_ylim(0, 1.8)
    ax.set_yticks([0, 0.5, 1.0, 1.5])
    ax.legend(loc="upper left", handlelength=2.0)
    marks = ["o", "s", "^", "D"]
    cols = [SEQ[1], SEQ[3], SEQ[5], INK]
    for k, N in enumerate(ns):
        rN = sorted([r for r in rows if r["N"] == N], key=lambda r: r["d"])
        bx.plot([r["d"] for r in rN], [100.0 / r["ratio_r_over_S"] for r in rN],
                color=cols[k], marker=marks[k], ms=3.6, mec="white", mew=0.4, lw=1.1,
                label=rf"$N = {_num(N)}$", zorder=3)
    bx.axhline(100, color=GRAY, lw=0.7, ls=(0, (2, 2)), zorder=1)
    bx.set_ylim(90, 101)
    bx.set_yticks([90, 92, 94, 96, 98, 100])
    bx.set_ylabel("lower bound / upper end (%)")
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
            for j, route in enumerate(("exact", "bound")):
                y = i * 2.7 + j
                left = 0.0
                for (lab, c), v in zip(steps, parts[route]):
                    if v > 0:
                        ax.barh(y, v, left=left, height=0.76, color=c, lw=0,
                                label=lab if (i == 0 and j == 1) else None)
                    left += v
                ax.text(left + xmax * 0.015, y, f"{left:.1f} s", va="center", fontsize=7,
                        color="#2b2a27")
                yt.append(y)
                yl.append(route)
            if ax is axes[0]:
                ax.text(-0.2, i * 2.7 + 0.5, rf"$m = {_num(m)}$",
                        transform=ax.get_yaxis_transform(), ha="right", va="center",
                        fontsize=8, gid="outside-ok")
        ax.set_yticks(yt)
        ax.set_yticklabels(yl)
        ax.set_xlim(0, xmax * 1.13)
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


def main():
    man = {}
    for fn in (fig_overview, fig_affine, fig_statistics, fig_resolution_atlas,
               fig_prescription, fig_trained_generators, fig_statistical_term,
               fig_ppc_cost):
        name = fn.__name__ + ".pdf"
        deps = fn()
        if deps is None:
            print(f"  skip {name}: input artifact absent or incomplete")
            continue
        man[name] = {"inputs": deps}
        print(f"  wrote paper/figures/{name}")
    with open(os.path.join(RES, "figures_manifest.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"_definition": ("sha256 of every artifact each manuscript "
                                   "figure is drawn from (tools/make_figures.py)"),
                   "figures": man}, fh, indent=1)


if __name__ == "__main__":
    main()
