"""
Shared style and plotting functions for the figure notebooks.

Style: Computer Modern (the font of the JMLR LaTeX class) for text and
mathematics, using the fonts shipped with matplotlib, so no LaTeX
installation is needed; fonts are embedded in the PDFs as TrueType.
Figure widths are given in inches relative to the JMLR text width.

Ported from rkhs_claude/simulations_stage_2/plot_simulations_v5.py,
rank_methods_v3.py, rank_methods_cathegory.py and plot_cifar_vary_n_v2.py.
"""

import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# experiments/methods.py holds the method names used in the manuscript
_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
from experiments.names import DISPLAY_NAMES  # noqa: E402

RESULTS = os.path.join(_REPO, "results")
OUTPUT = os.path.join(_REPO, "figures", "output")

#: JMLR text width in inches.
TEXT_WIDTH = 6.5


# ============================================================
# Style
# ============================================================
def set_style(base_size=8):
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,   # cmr10 has no unicode minus
        "axes.unicode_minus": False,
        "font.size": base_size,
        "axes.titlesize": base_size,
        "axes.labelsize": base_size,
        "xtick.labelsize": base_size - 1,
        "ytick.labelsize": base_size - 1,
        "legend.fontsize": base_size - 1,
        "legend.title_fontsize": base_size,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "grid.linewidth": 0.4,
        "lines.linewidth": 1.0,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "figure.dpi": 110,
    })


def save(fig, name):
    """Save `fig` as figures/output/<name>.pdf and return the path."""
    os.makedirs(OUTPUT, exist_ok=True)
    path = os.path.join(OUTPUT, f"{name}.pdf")
    fig.savefig(path)
    return path


def display_name(m):
    return DISPLAY_NAMES.get(m, m)


# ============================================================
# Colours and method order (as in the original figures)
# ============================================================
COLORS = {
    "PRE_U_grid": "#d62728", "PRE_U_grid_asvarPT": "#ff9999",
    "PRE_V_laplace_1op": "#ff7f0e",
    "KRE_U_grid": "#f1c40f", "KRE_U_grid_asvarPT": "#f9e79f",
    "VAR": "#d6d651", "VAR_split": "#8c8c1a", "VAR_split_LOO": "#4d4d00",
    "VAR_asvarPT": "#a1d99b", "VAR_asvarPT_split": "#41ab5d",
    "VAR_asvarPT_split_LOO": "#005a32",
    "VIS": "#5ccdff", "VIS_LOO": "#0091e4", "VIS_split": "#0048a7",
    "VIS_split_LOO": "#00224f",
    "TWO_grid_lam0": "#54278f", "TWO_grid_lam1em4": "#54278f",
    "CCE_grid_lam0": "#ae017e", "CCE_grid_lam1em4": "#ae017e",
    "LDA": "#666666",
}

#: Legend columns; also the order of the bars (column by column).
LAYOUT = [
    ["PRE_U_grid", "PRE_V_laplace_1op", "PRE_U_grid_asvarPT",
     "KRE_U_grid", "KRE_U_grid_asvarPT"],
    ["TWO_grid_lam0", "CCE_grid_lam0"],
    ["VAR", "VAR_split", "VAR_split_LOO",
     "VAR_asvarPT", "VAR_asvarPT_split", "VAR_asvarPT_split_LOO"],
    ["VIS", "VIS_LOO", "VIS_split", "VIS_split_LOO"],
    ["LDA"],
]

#: Methods left out of the ranking (Section 6.1 reports lambda = 0 only).
RANKING_DROP = ("TWO_grid_lam1em4", "CCE_grid_lam1em4")


def legend_handles(layout, present):
    """Handles laid out column by column (short columns padded)."""
    cols = [[m for m in col if m in present] for col in layout]
    cols = [c for c in cols if c]
    n_rows = max(len(c) for c in cols)
    handles = []
    for col in cols:
        for r in range(n_rows):
            if r < len(col):
                handles.append(Patch(facecolor=COLORS.get(col[r], "#888"), edgecolor="#333",
                                     linewidth=0.4, label=display_name(col[r])))
            else:
                handles.append(Line2D([], [], color="none", label=" "))
    return handles, len(cols)


# ============================================================
# Figures 1, 5-8: median squared error per (pi, pi') cell
# ============================================================
def load_npz(path):
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def _medse_panels(fig, spec, npz_path, layout):
    """
    Draw the 5 x 5 grid of one model into the area `spec` of `fig`.
    Returns the methods drawn, in legend order.
    """
    d = load_npz(npz_path)
    names = [str(n) for n in d["method_names"]]
    order = [m for col in layout for m in col if m in names]
    idx = [names.index(m) for m in order]
    pi_hat = d["pi_hat"][:, :, 0][..., idx]            # (n_s, n_t, reps, m)
    pi_s, pi_t = d["pi_source_grid"], d["pi_target_grid"]
    sq = (pi_hat - pi_t.reshape(1, -1, 1, 1)) ** 2
    with np.errstate(all="ignore"):
        height = np.nanmedian(sq, axis=2)              # (n_s, n_t, m)
        se = np.nanstd(sq, axis=2) / np.sqrt(sq.shape[2])
    n_s, n_t, n_m = height.shape
    x = np.arange(n_m)
    colors = [COLORS.get(m, "#888") for m in order]

    outer = GridSpecFromSubplotSpec(n_s, n_t, subplot_spec=spec, hspace=0.24, wspace=0.32)

    def bars(ax, h, s):
        ax.bar(x, h, width=0.9, color=colors, linewidth=0,
               yerr=np.vstack([np.minimum(s, h), s]),
               error_kw=dict(elinewidth=0.3, capsize=0.8, capthick=0.3, ecolor="#333"))
        ax.set_xticks([])
        ax.set_xlim(-0.7, n_m - 0.3)
        ax.grid(True, axis="y", alpha=0.3)
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.tick_params(axis="y", labelsize=mpl.rcParams["ytick.labelsize"] - 2.5, pad=1.2)

    for i in range(n_s):
        for j in range(n_t):
            h, s = height[i, j], se[i, j]
            tops = (h + s)[np.isfinite(h + s)]
            q85 = np.quantile(tops, 0.85)
            if q85 > 0 and tops.max() > 2 * q85:
                cap = 1.15 * q85
                inner = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[i, j],
                                                height_ratios=[1, 4], hspace=0.1)
                ax_top, ax = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
                bars(ax_top, h, s)
                bars(ax, h, s)
                ax.set_ylim(0, cap)
                ax_top.set_ylim(cap, tops.max() * 1.08)
                ax_top.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=1, min_n_ticks=1))
                ax_top.spines["bottom"].set_visible(False)
                ax.spines["top"].set_visible(False)
                kw = dict(marker=[(-1, -0.5), (1, 0.5)], markersize=5, linestyle="none",
                          color="k", mec="k", mew=0.5, clip_on=False)
                ax_top.plot([0, 1], [0, 0], transform=ax_top.transAxes, **kw)
                ax.plot([0, 1], [1, 1], transform=ax.transAxes, **kw)
                title_ax = ax_top
            else:
                ax = fig.add_subplot(outer[i, j])
                bars(ax, h, s)
                ax.set_ylim(bottom=0)
                title_ax = ax
            if i == 0:
                title_ax.set_title(rf"$\pi' = {pi_t[j]:.1f}$")
            if j == 0:
                ax.set_ylabel(rf"$\pi = {pi_s[i]:.1f}$")
    return order


def _model_title(npz_path, title):
    return title if title is not None else os.path.splitext(os.path.basename(npz_path))[0]


def _medse_legend(fig, layout, order, H):
    """Legend below the panels and the shared y label (margins in inches)."""
    handles, ncol = legend_handles(layout, set(order))
    small = mpl.rcParams["font.size"] - 2
    fig.legend(handles=handles, title="Methods", loc="upper center", ncol=ncol,
               frameon=False, bbox_to_anchor=(0.5, 0.74 / H),
               fontsize=small, title_fontsize=small + 1,
               columnspacing=1.0, handlelength=1.1, handleheight=0.6,
               labelspacing=0.15)
    fig.supylabel(r"Median SqErr ($\pm$SE)", x=0.0, fontsize=mpl.rcParams["axes.labelsize"])


def medse_figure(npz_path, layout=LAYOUT, figsize=(TEXT_WIDTH, 4.8), title=None):
    """
    5 x 5 grid (rows: pi, columns: pi').  In each panel one bar per method
    with height = median over replications of (pi_hat - pi')^2; whiskers:
    standard deviation of the squared errors / sqrt(number of replications).
    A panel whose largest bar is more than twice the 85% quantile of all
    bars gets a broken y axis, so that the remaining bars stay readable.
    The figure title defaults to the file name without extension (e.g. "M1").
    """
    H = figsize[1]
    fig = plt.figure(figsize=figsize)
    spec = GridSpec(1, 1, figure=fig, left=0.095, right=0.995,
                    top=1 - 0.40 / H, bottom=0.84 / H)[0]
    order = _medse_panels(fig, spec, npz_path, layout)
    _medse_legend(fig, layout, order, H)
    fig.suptitle(_model_title(npz_path, title), y=1 - 0.04 / H,
                 fontsize=mpl.rcParams["font.size"] + 2)
    return fig


def medse_pair_figure(npz_paths, layout=LAYOUT, figsize=(TEXT_WIDTH, 8.6), titles=None):
    """
    Two models on one page: the 5 x 5 grid of medse_figure for each model,
    stacked vertically, each with its own title, and one shared legend.
    """
    H = figsize[1]
    top, gap, bottom = 0.40, 0.50, 0.84            # inches
    block = (H - top - gap - bottom) / 2
    fig = plt.figure(figsize=figsize)
    blocks = GridSpec(2, 1, figure=fig, left=0.095, right=0.995,
                      top=1 - top / H, bottom=bottom / H, hspace=gap / block)
    titles = titles or [None, None]
    order = []
    for k, path in enumerate(npz_paths):
        order += _medse_panels(fig, blocks[k], path, layout)
        y_grid_top = 1 - (top + k * (block + gap)) / H
        fig.text(0.5, y_grid_top + 0.36 / H, _model_title(path, titles[k]),
                 ha="center", va="top", fontsize=mpl.rcParams["font.size"] + 2)
    _medse_legend(fig, layout, order, H)
    return fig


# ============================================================
# Figure 2: average ranks
# ============================================================
def _fractional_ranks(v):
    """Ranks 1 = smallest; ties share their average rank; NaN ranked last."""
    v = np.where(np.isnan(v), np.inf, v)
    return pd.Series(v).rank(method="average").to_numpy()


def ranks_per_model(npz_paths, labels, drop=RANKING_DROP):
    """
    For every (pi, pi') cell of every model rank the methods by their median
    squared error.  As in the original code, the ranks are computed among
    all methods in the file and the methods in `drop` are removed afterwards.
    Returns {label: DataFrame(cells x methods)}.
    """
    out = {}
    for path, lab in zip(npz_paths, labels):
        d = load_npz(path)
        names = [str(n) for n in d["method_names"]]
        sq = (d["pi_hat"][:, :, 0] - d["pi_target_grid"].reshape(1, -1, 1, 1)) ** 2
        with np.errstate(all="ignore"):
            med = np.nanmedian(sq, axis=2).reshape(-1, len(names))
        r = np.vstack([_fractional_ranks(row) for row in med])
        out[lab] = pd.DataFrame(r, columns=names).drop(columns=list(drop), errors="ignore")
    return out


def ranking_figure(ranks, figsize=(TEXT_WIDTH, 3.0)):
    """Average rank overall (left panel) and per model; methods sorted by overall rank."""
    overall = pd.concat(ranks.values()).mean().sort_values()
    order = list(overall.index)
    y = np.arange(len(order))
    colors = [COLORS.get(m, "#888") for m in order]
    n = len(ranks)
    fig, axes = plt.subplots(1, n + 1, figsize=figsize, sharey=True,
                             gridspec_kw={"width_ratios": [1.5] + [1] * n})
    panels = [("Overall", overall)] + [(k, v.mean()[order]) for k, v in ranks.items()]
    for ax, (title, vals) in zip(axes, panels):
        ax.barh(y, vals[order], color=colors, edgecolor="#333", linewidth=0.3, height=0.75)
        ax.set_title(title)
        ax.set_xlim(0.5, len(order) + 1)
        ax.set_xticks([5, 10, 15])
        ax.grid(True, axis="x", alpha=0.3)
        ax.tick_params(axis="y", length=0)
    for k, v in enumerate(overall[order]):
        axes[0].text(v + 0.2, k, f"{v:.1f}", va="center", fontsize=mpl.rcParams["font.size"] - 2)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([display_name(m) for m in order])
    axes[0].invert_yaxis()
    for ax in axes:
        ax.set_xlabel("Average rank")
    fig.tight_layout(w_pad=0.6)
    return fig, overall


def best_per_family(overall_ranking):
    """Best method of each family (PRE, KRE, VAR, VIS, TWO, CCE, LDA), ordered by rank."""
    families = ["VIS", "VAR", "PRE", "KRE", "TWO", "CCE", "LDA"]
    best = {}
    for m in overall_ranking.index:
        fam = next((f for f in families if m.startswith(f)), m.split("_")[0])
        best.setdefault(fam, m)
    return list(best.values())


# ============================================================
# Figures 3-4: CIFAR-10
# ============================================================
CIFAR_TASK_TITLES = {          # as in the manuscript's figures
    "easy": "easy: frog vs ship",
    "difficult": "difficult: cat vs dog",
    "groups": "groups: animals vs vehicles",
}


def cifar_figure(df, pi_target, methods, center="median",
                 tasks=("easy", "difficult", "groups"), figsize=(TEXT_WIDTH, 3.4)):
    """
    Top row: median (or mean) squared error against n_L; bottom row:
    median (or mean) fitting time in seconds.  Logarithmic vertical axes.
    Text as in the manuscript's figures; legend on the right.
    """
    df = df[df["pi_target"] == pi_target]
    pi_source = float(df["pi_source"].iloc[0])
    df = df[df["method"].isin(methods)].copy()
    df["sq_err"] = (df["pi_hat"] - df["pi_target"]) ** 2
    agg = df.groupby(["scenario", "n_source", "method"], as_index=False).agg(
        err=("sq_err", center), time=("time_s", center))
    order = [m for col in LAYOUT for m in col if m in methods] + \
            [m for m in methods if m not in {x for c in LAYOUT for x in c}]

    fig, axes = plt.subplots(2, len(tasks), figsize=figsize, sharex=True)
    for c, task in enumerate(tasks):
        sub = agg[agg["scenario"] == task]
        for m in order:
            r = sub[sub["method"] == m].sort_values("n_source")
            kw = dict(color=COLORS.get(m, "#888"), marker="o", markersize=2, linewidth=0.9)
            axes[0, c].plot(r["n_source"], r["err"], **kw)
            axes[1, c].plot(r["n_source"], r["time"], **kw)
        axes[0, c].set_title(CIFAR_TASK_TITLES.get(task, task))
        axes[1, c].set_xlabel(r"$n_L$ (source)")
        for r_ in (0, 1):
            axes[r_, c].set_yscale("log")
            axes[r_, c].grid(True, which="major", alpha=0.3)
            axes[r_, c].set_xticks([200, 400, 600, 800, 1000])
    axes[0, 0].set_ylabel("Median SqErr" if center == "median" else "MSE")
    axes[1, 0].set_ylabel("Time (s) (log)")
    handles = [Patch(facecolor=COLORS.get(m, "#888"), edgecolor="#333", linewidth=0.4,
                     label=display_name(m)) for m in order]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.80, 0.5),
               frameon=False, fontsize=mpl.rcParams["font.size"] - 1,
               handlelength=1.1, handleheight=0.7)
    fig.suptitle(rf"CIFAR ($\pi$ = {pi_source:.2f}, $\pi'$ = {pi_target:.2f})",
                 fontsize=mpl.rcParams["font.size"] + 2)
    fig.tight_layout(rect=(0, 0, 0.80, 1), h_pad=0.6, w_pad=0.8)
    return fig
