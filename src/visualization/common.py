"""Shared design system for the figures. Units on the overlay axis are 1/100 inch."""
import json, math, os, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "figures" / "generated"
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
import theme as T                      # registers Caladea, sets rcParams
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle, Wedge, Polygon, Ellipse
from matplotlib.text import Text

plt.rcParams["font.family"] = ["Caladea", "STIXGeneral"]
E = ROOT / "experiments/prospective_validation/outputs"
HO = ROOT / "experiments/prospective_validation/holdout/outputs"
X = ROOT / "experiments/extra_baselines_20261129/outputs"
DATA = ROOT / "experiments/prospective_validation/data"

INK, MUTED, RULE, BAND = "#1b1d26", "#585b66", "#c8cad1", "#f1f2f5"
RATING, EWMA, PRIOR, SHRUNK, PLAIN = "#23356E", "#1E88C8", "#C77700", "#A8325E", "#8c8c91"
CAT = {"CREATION": "#1f7a5c", "POSSESSION": "#5a4a8c", "DEFENDING": "#8a6a12", "NEGATIVE": "#9b2d30"}
PHASE = ["#2f4b7c", "#1f7a74", "#5a4a8c", "#9a6a00", "#8c3b55"]
FACTS, CHECKS = {}, {}


def tint(c, a=0.86):
    r = np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple(r + (1 - r) * a)


SQUASH = float(os.environ.get("SQUASH", 1))   # compact variants: same type, tighter vertical spacing


def canvas(h, w=6.5):
    fig = plt.figure(figsize=(w, h * SQUASH))
    o = fig.add_axes([0, 0, 1, 1], zorder=1)
    o.set_xlim(0, w * 100); o.set_ylim(0, h * 100); o.axis("off")
    return fig, o


def axes_at(fig, x, y, w, h, z=2):
    o = fig.axes[0]
    (x0, x1), (y0, y1) = o.get_xlim(), o.get_ylim()
    ax = fig.add_axes([(x - x0) / (x1 - x0), (y - y0) / (y1 - y0), w / (x1 - x0), h / (y1 - y0)], zorder=z)
    ax.patch.set_alpha(0)
    return ax


FS = float(os.environ.get("FS", 1))


def txt(o, x, y, s, size=7.6, **kw):
    size = size * FS
    kw.setdefault("va", "center"); kw.setdefault("color", INK); kw.setdefault("linespacing", 1.1)
    kw.setdefault("zorder", 6)
    return o.text(x, y, s, fontsize=size, **kw)


def head(o, x, y, letter, s):
    txt(o, x, y, f"{letter}", 9.5, fontweight="bold")
    txt(o, x + 12, y, s, 8.6, fontweight="bold")


def box(o, x, y, w, h, fc=BAND, ec="none", r=5, lw=0.7, ls="-", z=0):
    o.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def arrow(o, x0, y0, x1, y1, color=INK, lw=0.9, ls="-", rad=0.0, ms=7, z=3):
    o.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=z, arrowprops=dict(
        arrowstyle="-|>", color=color, lw=lw, ls=ls, mutation_scale=ms, shrinkA=0, shrinkB=0,
        connectionstyle=f"arc3,rad={rad}"))


def sg(v, d=3):
    return f"{v:+.{d}f}".replace("-", "−")


# ------------------------------------------------------------ original vector illustrations
def pitch(o, x, y, w, h, color=INK, fc="none", lw=0.7, z=2):
    kw = dict(fc="none", ec=color, lw=lw, zorder=z + .1)
    o.add_patch(Rectangle((x, y), w, h, fc=fc, ec=color, lw=lw, zorder=z))
    o.plot([x + w / 2] * 2, [y, y + h], color=color, lw=lw, zorder=z + .1)
    o.add_patch(Circle((x + w / 2, y + h / 2), h * .16, **kw))
    for x0 in (x, x + w - w * .15):
        o.add_patch(Rectangle((x0, y + h * .22), w * .15, h * .56, **kw))


def player(o, cx, y, s, color=INK, z=4):
    """a small figure of height s standing on y"""
    o.add_patch(Circle((cx, y + s * .86), s * .13, fc=color, ec="none", zorder=z))
    o.add_patch(Polygon([(cx - s * .20, y + s * .70), (cx + s * .20, y + s * .70), (cx + s * .13, y + s * .36),
                         (cx - s * .13, y + s * .36)], closed=True, fc=color, ec="none", zorder=z))
    for d in (-1, 1):
        o.plot([cx + d * s * .07, cx + d * s * .19], [y + s * .38, y + s * .02], color=color, lw=s * .09, zorder=z, solid_capstyle="round")
        o.plot([cx + d * s * .19, cx + d * s * .32], [y + s * .66, y + s * .44], color=color, lw=s * .06, zorder=z, solid_capstyle="round")


def ball(o, cx, cy, r, color=INK, z=5):
    o.add_patch(Circle((cx, cy), r, fc="white", ec=color, lw=0.7, zorder=z))
    o.add_patch(Polygon([(cx + r * .45 * math.cos(a), cy + r * .45 * math.sin(a))
                         for a in np.linspace(math.pi / 2, math.pi * 2.5, 6)[:5]], fc=color, ec="none", zorder=z + .1))


def sheet(o, x, y, w, h, color=INK, rows=4, z=3):
    """a match record: a small table"""
    o.add_patch(Rectangle((x, y), w, h, fc="white", ec=color, lw=0.7, zorder=z))
    o.add_patch(Rectangle((x, y + h - h / (rows + 1)), w, h / (rows + 1), fc=color, ec="none", zorder=z + .1))
    for i in range(1, rows):
        o.plot([x, x + w], [y + h * i / (rows + 1)] * 2, color=tint(color, .5), lw=0.5, zorder=z + .1)
    for f in (.4, .7):
        o.plot([x + w * f] * 2, [y, y + h - h / (rows + 1)], color=tint(color, .5), lw=0.5, zorder=z + .1)


def screen(o, x, y, w, h, color=INK, z=3):
    """video review: a screen with a play triangle"""
    o.add_patch(Rectangle((x, y), w, h, fc="white", ec=color, lw=0.9, zorder=z))
    o.add_patch(Polygon([(x + w * .40, y + h * .28), (x + w * .40, y + h * .72), (x + w * .68, y + h * .5)], fc=color, ec="none", zorder=z + .1))
    o.plot([x + w * .3, x + w * .7], [y - 4, y - 4], color=color, lw=1.1, zorder=z)
    o.plot([x + w * .5] * 2, [y - 4, y], color=color, lw=1.1, zorder=z)


def lock(o, cx, cy, s, color=INK, z=5):
    o.add_patch(Wedge((cx, cy + s * .18), s * .30, 0, 180, width=s * .09, fc=color, ec="none", zorder=z))
    o.add_patch(Rectangle((cx - s * .42, cy - s * .36), s * .84, s * .56, fc=color, ec="none", zorder=z))
    o.add_patch(Circle((cx, cy - s * .06), s * .08, fc="white", ec="none", zorder=z + .1))


def spark(o, x, y, w, h, vals, color, lw=1.1, fill=False, bars=False, z=4):
    v = np.asarray(vals, float); v = v / v.max()
    xs = x + np.linspace(0, w, len(v))
    if bars:
        for xx, vv in zip(xs, v):
            o.add_patch(Rectangle((xx - w / len(v) * .35, y), w / len(v) * .7, h * vv, fc=color, ec="none", zorder=z))
    else:
        o.plot(xs, y + h * v, color=color, lw=lw, zorder=z)
    o.plot([x - 2, x + w + 2], [y, y], color=RULE, lw=0.5, zorder=z - .1)


def interval(o, px, y, d, color, marker, filled, ls="-", ms=5.4, cap=3):
    o.plot([px(d[1]), px(d[2])], [y, y], color=color, lw=1.6, ls=ls, zorder=3)
    for v in d[1:]:
        o.plot([px(v)] * 2, [y - cap, y + cap], color=color, lw=1.0, zorder=3)
    o.plot(px(d[0]), y, marker, ms=ms, mec=color, mfc=color if filled else "white", mew=1.2, zorder=5)


def axis(o, px, ticks, y0, y1=None, zero=True, size=7.4):
    if zero and y1 is not None:
        o.plot([px(0)] * 2, [y0, y1], color=INK, lw=0.8, ls=(0, (3, 2)), zorder=2)
    o.plot([px(ticks[0][0]), px(ticks[-1][0])], [y0, y0], color=INK, lw=0.7)
    for v, s in ticks:
        o.plot([px(v)] * 2, [y0, y0 - 3.5], color=INK, lw=0.7)
        txt(o, px(v), y0 - 10, s, size, ha="center")


def save(fig, name):
    """checks overlaps and out-of-canvas text, then writes svg, pdf and png"""
    if SQUASH < 1:
        name += "_c"
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    items = [(t.get_text(), t.get_window_extent(r), t.get_fontsize()) for t in fig.findobj(Text)
             if t.get_visible() and t.get_text().strip()]
    W, H = fig.canvas.get_width_height()
    bad = []
    for i, (a, x, _) in enumerate(items):
        if x.x0 < -1 or x.y0 < -0.5 or x.x1 > W + 1 or x.y1 > H + 1:
            bad.append(("outside", a[:30]))
        for b, y, _ in items[i + 1:]:
            if min(x.x1, y.x1) - max(x.x0, y.x0) > 1.0 and min(x.y1, y.y1) - max(x.y0, y.y0) > 1.5:
                bad.append(("overlap", a[:30], b[:30]))
    CHECKS[name] = dict(problems=bad, min_pt=min(s for *_, s in items), size_in=[float(v) for v in fig.get_size_inches()])
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg", "pdf"):
        meta = {"Date": None} if ext == "svg" else ({"CreationDate": None} if ext == "pdf" else None)
        fig.savefig(OUT / f"{name}.{ext}", dpi=600, metadata=meta)
    plt.close(fig)
    (OUT / f"{name}.facts.json").write_text(json.dumps(FACTS.get(name, {}), indent=1, default=float))
    (OUT / f"{name}.checks.json").write_text(json.dumps(CHECKS[name], indent=1))
    print(name, bad if bad else "ok", "min pt", CHECKS[name]["min_pt"])


# ------------------------------------------------------------ frozen results
def read(name, base=E):
    return pd.read_csv(base / f"{name}.csv")


def results():
    M = read("metrics"); M = M[(M.pipeline == "B_train") & (M.horizon == 3) & (M.split == "test")].set_index("method")
    B = read("bootstrap"); B = B[B.pipeline == "B_train"]
    nm = read("metrics", X).set_index("method").test_mae
    nc = read("contrasts", X).set_index(["first", "second"])

    def con(a, b, h=3):
        """(difference, low, high) for MAE(a) - MAE(b), test set"""
        if h == 3 and (a, b) in nc.index:
            r = nc.loc[(a, b)]; return (r.mae_diff, r.ci_lo, r.ci_hi)
        if h == 3 and (b, a) in nc.index:
            r = nc.loc[(b, a)]; return (-r.mae_diff, -r.ci_hi, -r.ci_lo)
        s = B[(B.horizon == h) & (B["first"] == a) & (B["second"] == b)]
        if len(s):
            r = s.iloc[0]; return (r.mae_diff, r.ci_lo, r.ci_hi)
        r = B[(B.horizon == h) & (B["first"] == b) & (B["second"] == a)].iloc[0]
        return (-r.mae_diff, -r.ci_hi, -r.ci_lo)

    def mae(k):
        return float(M.MAE_full[k]) if k in M.index else float(nm[k])
    return M, B, con, mae
