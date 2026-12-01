"""Shared academic plotting theme. Figures are drawn at final size."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "experiments" / "prospective_validation"
OUT, HOLD = EXP / "outputs", EXP / "holdout" / "outputs"
FIG = HERE.parent / "figures"
DIA = HERE.parent / "diagrams"
WIDTH = 6.5

CALADEA = Path("/Applications/LibreOffice.app/Contents/Resources/fonts/truetype")
for f in sorted(CALADEA.glob("Caladea-*.ttf")):
    font_manager.fontManager.addfont(str(f))

INK, GREY, MUTED, GRID = "#222222", "#858585", "#5c5c5c", "#e6e6e6"
A, CONV, PRIOR, ADVERSE = "#264653", "#2878B5", "#D48435", "#A23E48"
STYLE = {
    "variant_A": dict(label="Variant A", color=A, marker="o", ls="-"),
    "conv_ewma": dict(label="Conventional EWMA", color=CONV, marker="s", ls="--"),
    "prior50_ewma": dict(label="Prior-50 EWMA†", color=PRIOR, marker="D", ls="-."),
    "career_to_date": dict(label="Career-to-date", color=GREY, marker="^", ls=":"),
}
NAMES = {
    "variant_A": "Variant A", "conv_ewma": "Conventional EWMA", "prior50_ewma": "Prior-50 EWMA†",
    "variant_B": "Variant B", "variant_C": "Variant C", "conv_ewma_recursive": "Recursive EWMA",
    "career_to_date": "Career-to-date", "season_to_date": "Season-to-date", "last5": "Last-5",
    "last3": "Last-3", "last1": "Last-1", "position_prior": "Position prior",
}

plt.rcParams.update({
    "font.family": "Caladea", "font.size": 8.5, "mathtext.fontset": "stix",
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "axes.linewidth": 0.6,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.fontsize": 8, "svg.fonttype": "path", "pdf.fonttype": 42, "savefig.facecolor": "white",
    "axes.unicode_minus": True, "lines.solid_capstyle": "butt", "lines.dash_capstyle": "butt", "svg.hashsalt": "ssac248",
})

REGISTRY = {}  # name -> open figure (used by the validator)


def read(name, base=OUT):
    return pd.read_csv(base / f"{name}.csv")


def style(method):
    return STYLE.get(method, dict(label=NAMES.get(method, method), color=GREY, marker="o", ls=":"))


def panel(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=9.5, fontweight="bold",
            ha="right", va="bottom")


def bare_y(ax):
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def handles(methods, line=False):
    return [Line2D([], [], color=STYLE[m]["color"], marker=STYLE[m]["marker"], ms=5,
                   ls=STYLE[m]["ls"] if line else "none", label=STYLE[m]["label"]) for m in methods]


def save(fig, name, folder=None):
    folder = folder or FIG
    folder.mkdir(parents=True, exist_ok=True)
    for ext, kw in [("svg", {}), ("pdf", {}), ("png", {"dpi": 600})]:
        meta = {"Date": None} if ext == "svg" else ({"CreationDate": None} if ext == "pdf" else {})
        # no bbox_inches="tight": the figure keeps its exact final size
        fig.savefig(folder / f"{name}.{ext}", metadata=meta or None, **kw)
    REGISTRY[name] = fig
