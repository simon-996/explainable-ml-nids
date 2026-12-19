"""Render a paired interval plot from an E2 stability report."""
import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter


def plot(report, path):
    if path.exists():
        raise FileExistsError(path)
    ink, rule = "#192f44", "#d8e1e7"
    methods = [("shap", "Exact SHAP", "#086e78", "o"), ("lime", "LIME", "#ae471c", "D")]
    labels = [("jaccard", "Top-five overlap"), ("order", "Rank correlation"),
              ("sign", "Sign agreement")]
    fig = Figure(figsize=(9.2, 5.35), facecolor="white")
    fig.text(.035, .924, "Explanation stability across repeated runs", size=17,
             weight="bold", color=ink)
    n = report["fixed"]["overall"]["cases"]
    fig.text(.035, .864, f"CICIDS2017   /   {n} validation cases   /   10 runs per comparison",
             color="#435769", size=11)
    fig.legend([Line2D([], [], color=c, marker=m, markersize=6, lw=2)
                for _, _, c, m in methods], [v[1] for v in methods],
               loc="upper right", bbox_to_anchor=(.977, .89), ncol=2,
               labelcolor=ink, frameon=False, fontsize=10, columnspacing=1.15)
    for col, (arm, title) in enumerate([("fixed", "Fixed detector"), ("refit", "Refitted detector")]):
        ax = fig.add_axes([.245+col*.38, .245, .33, .49])
        ax.set_title(title, loc="left", color=ink, weight="bold", pad=10, size=12)
        ax.set_xlim(.38, 1.025)
        ax.set_ylim(-.52, 2.52)
        ax.set_xticks([.4, .6, .8, 1.])
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.set_yticks([])
        ax.grid(axis="x", color=rule, linewidth=.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors="#435769", labelsize=10, pad=6)
        for y in [-.5, .5, 1.5, 2.5]:
            ax.axhline(y, color=rule, lw=.75)
        for row, (key, label) in enumerate(labels):
            if col == 0:
                ax.text(-.635, 2-row, label, transform=ax.get_yaxis_transform(),
                        va="center", color=ink, size=11)
            for i, (method, _, color, marker) in enumerate(methods):
                value, lo, hi = report[arm]["intervals"][key][method]
                if not .38 <= lo <= value <= hi <= 1.000001:
                    raise ValueError("Adjust the axis range for this report")
                y = 2-row+.18-i*.36
                ax.plot([lo, hi], [y, y], color=color, lw=2)
                ax.plot(value, y, marker=marker, color=color, ms=6)
                left = value > .81
                ax.text(lo-.027 if left else hi+.027, y, f"{value:.3f}", color=color, size=10,
                        va="center", ha="right" if left else "left")
    fig.text(.035, .105, "Points show case means. Lines show 95% bootstrap intervals stratified by detector outcome.",
             size=10, color=ink)
    fig.text(.035, .05, "Rank and sign comparisons use shared features. The two comparisons share one baseline run.",
             size=10, color=ink)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.report.read_text(encoding="utf-8")), args.path)
