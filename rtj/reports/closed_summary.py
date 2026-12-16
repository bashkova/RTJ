"""Compare recorded and simulated swarm statistics over the first 50 seconds."""
import argparse
from pathlib import Path

import pandas as pd


SERIES = (
    (0, "Experiment", "#21262b", "o", "-"),
    (2, "Fit on 2 robots", "#07806e", "s", "-"),
    (3, "Fit on 3 robots", "#8b5799", "^", "--"),
)
PANELS = (
    ("speed_cm_s", "Mean speed (cm/s)", [0, 1, 2, 3]),
    ("nearby_fraction", "Robots with a neighbour", [0, .25, .50, .75, 1]),
    ("msd_10s_cm2", "10 s mean squared displacement (cm²)", [0, 3, 6, 9, 12, 15]),
)


def plot(source, out):
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    raw = pd.read_csv(source)
    raw = raw[raw.model.isin(["observed", "local"]) & (raw.seconds == 50)].copy()
    raw["train_n"] = raw["train_n"].fillna(0).astype(int)
    sizes = sorted(set(raw.test_n) - {40})
    data = raw.set_index(["train_n", "test_n"])
    navy, grey = "#142e46", "#425a70"
    style = {"svg.fonttype": "none", "svg.hashsalt": "rtj", "font.family": "DejaVu Sans",
             "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False}
    with mpl.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.65))
        fig.subplots_adjust(left=.054, right=.985, bottom=.22, top=.69, wspace=.23)
        fig.text(.028, .895, "Swarm motion over the first 50 seconds", size=18, weight="bold", color=navy)
        fig.text(.03, .04, "N = 4–30 from series 3.   "
                 "N = 40 from a separate recording (shaded).", size=10, color=grey)
        for ax, (metric, title, ticks) in zip(axes, PANELS):
            ax.set_title(title, fontsize=11, weight="bold", color=navy, loc="left", pad=10)
            ax.set_xlim(2.8, 43)
            ax.set_ylim(-.04 * ticks[-1], 3.6 if metric == "speed_cm_s" else 1.03 * ticks[-1])
            ax.set_xticks([4, 8, 12, 16, 20, 24, 30, 40])
            ax.set_xlabel("Robots per arena", fontsize=10, color=grey, labelpad=5)
            ax.set_yticks(ticks)
            if metric == "nearby_fraction":
                ax.set_yticklabels([f"{t:.0%}" for t in ticks])
            ax.tick_params(length=0, pad=5, labelsize=10, colors=grey)
            ax.spines["bottom"].set_visible(False)
            ax.axvspan(35, 43, color="#edf3f7", zorder=-2)
            ax.grid(axis="y", color="#dce6ee", lw=.9)
            for i, (name, label, colour, marker, line) in enumerate(SERIES):
                values = data.loc[name, metric]
                props = dict(color=colour, marker=marker, markersize=6 if i else 6.5,
                             markeredgewidth=.7, markeredgecolor="white", zorder=7-i)
                ax.plot(sizes, values.loc[sizes], label=label, lw=1.6, ls=line, **props)
                # Separate close values inside the shaded column without connecting the recordings.
                ax.plot(40 + (i - 1) * 1.3, values.loc[40], **props)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, frameon=False, loc="center left", bbox_to_anchor=(.021, .815),
                   fontsize=11, ncol=3, handletextpad=.5, columnspacing=2, labelcolor=grey)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=100, metadata={"Date": None} if out.suffix == ".svg" else {})
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("runs/transfer/simulation.csv"))
    parser.add_argument("--out", type=Path, default=Path("runs/transfer/summary.svg"))
    args = parser.parse_args()
    plot(args.input, args.out)
