"""Shared figure style for the blog / workshop paper.

Conventions (after the matplotlib set-ups that conference papers use, e.g. tueplots bundles for NeurIPS/ICLR, and
Rougier et al. 2014, "Ten simple rules for better figures"):
  * every figure is drawn at its final printed size (full text width 6.5 in, or a stated fraction), so one font size
    in points means the same size in every figure; insert it in the document at width = figure width x 72 pt;
  * one sans-serif font (Arial), 8 pt labels, 7 pt ticks and legends, panel letters in bold;
  * one colour per condition across all figures (Okabe-Ito / Tol, colour-blind safe);
  * thin axes and outward ticks, no top/right spines, light horizontal grid behind the data, frameless legends;
  * error bars thin with small caps; PNG at 300 dpi plus a vector PDF.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

FULL = 6.5        # text width of the document, inches

# one colour per condition, used everywhere
UNCH = "#6B6B6B"      # unchanged model
RAND = "#C7C7C7"      # random direction removed
PRE = "#0072B2"       # pre-answer direction
USUAL = "#D55E00"     # usual direction
USUAL_LIGHT = "#F2A477"
NOSUB = "#CC79A7"     # no safe subtraction
SAFE = "#009E73"      # safe models / aligned answers
MIS = "#B2182B"       # misaligned answers
BASE_LINE = "#222222" # Qwen-Instruct reference line
EM_LINE = PRE
GRID = "#E6E6E6"

EBAR = {"elinewidth": 0.7, "ecolor": "#303030", "capsize": 1.8, "capthick": 0.7}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.frameon": False, "legend.handlelength": 1.2, "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.2, "legend.borderaxespad": 0.2,
    "axes.linewidth": 0.6, "axes.edgecolor": "#303030", "axes.labelcolor": "#202020", "axes.titlepad": 4,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.titlelocation": "left", "axes.titleweight": "normal",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.color": "#303030", "ytick.color": "#303030", "xtick.direction": "out", "ytick.direction": "out",
    "grid.color": GRID, "grid.linewidth": 0.5,
    "lines.linewidth": 1.2, "lines.markersize": 3.5, "patch.linewidth": 0,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def panel(ax, letter, title=None, dx=0.0):
    """Bold panel letter and a plain title, left-aligned just above the axes (dx shifts both, in axes fraction)."""
    kw = dict(xycoords="axes fraction", textcoords="offset points", va="bottom", ha="left", annotation_clip=False)
    ax.annotate(letter, (dx, 1), xytext=(0, 5), fontweight="bold", fontsize=8.5, **kw)
    if title: ax.annotate(title, (dx, 1), xytext=(10, 5), fontsize=8, **kw)


def ygrid(ax):
    ax.yaxis.grid(True); ax.xaxis.grid(False)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png"); fig.savefig(OUT / f"{name}.pdf"); plt.close(fig)
    print("wrote", OUT / f"{name}.png")
