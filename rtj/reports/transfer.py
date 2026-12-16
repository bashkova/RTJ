"""Rebuild the transfer figure in the README from the two translation score tables."""
import argparse
import csv
from pathlib import Path

from rtj.paths import LOCAL_RESULTS


def read_scores(path):
    with path.open(encoding="utf-8") as file:
        return {(row["recording"], row["regime"]): float(row["gain_pct"])
                for row in csv.DictReader(file) if row["gain_pct"]}


def plot(folder, out):
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "rtj",
                         "font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False})
    scores = read_scores(folder / "scores.csv")
    gap = read_scores(folder / "scores_gap.csv")
    sizes = sorted({int(k.split("_N")[1]) for k, _ in scores if k.startswith("exp2_")})
    external = "N40_PWM20_D40"
    navy, blue, teal, grey = "#162e47", "#285ab1", "#078473", "#425a70"
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.65))
    fig.subplots_adjust(left=.065, right=.985, bottom=.22, top=.73, wspace=.16)
    fig.text(.028, .91, "Reduction in velocity RMSE with neighbour terms", size=18,
             weight="bold", color=navy)
    fig.text(.029, .836, "Coefficients fitted once at N = 16     /     0.20 s forecast     /     PWM 20",
             size=11, color=grey)
    for ax, regime, title in zip(axes, ["all", "any_pair"],
                                 ["All observations", "During close encounters"]):
        ax.set_title(title, fontsize=12, weight="bold", color=navy, loc="left")
        ax.set_ylim(0, 17)
        ax.set_xlim(4.5, 44)
        ax.set_xticks(sizes + [40])
        ax.set_yticks([0, 4, 8, 12, 16], [f"{i}%" for i in [0, 4, 8, 12, 16]])
        ax.tick_params(length=0, pad=6, labelsize=10, colors=grey)
        ax.set_xlabel("Robots", color=grey, fontsize=10)
        ax.spines["bottom"].set_color("#bccbd7")
        ax.axvspan(35, 44, color="#f0f4f8", zorder=-2)
        ax.grid(axis="y", color="#dde6ed", zorder=0)
        for sweep, color, marker in [(2, blue, "o"), (3, teal, "^")]:
            ax.plot(sizes, [scores[f"exp{sweep}_N{n}", regime] for n in sizes],
                    marker=marker, markersize=6.5, color=color, lw=1.6,
                    label=f"Sweep {sweep}", zorder=4)
        value = scores[external, regime]
        ax.scatter(40, value, s=48, marker="D", color=navy, label="Separate recording", zorder=5)
        ax.text(40, value + 1.15, f"{value:.2f}%", color=navy, ha="center",
                fontsize=10, weight="bold")
        ax.scatter(40, gap[external, regime], s=48, marker="D", facecolor="white", linewidth=1.5,
                   edgecolor=navy, label="Separate recording, one-frame gap", zorder=4)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, labelcolor=grey,
               fontsize=10.2, bbox_to_anchor=(.5, .012), columnspacing=2, handletextpad=.45)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, metadata={"Date": None} if out.suffix == ".svg" else {})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=LOCAL_RESULTS / "drift_transfer")
    parser.add_argument("--out", type=Path, default=Path("runs/transfer.svg"))
    args = parser.parse_args()
    plot(args.folder, args.out)
