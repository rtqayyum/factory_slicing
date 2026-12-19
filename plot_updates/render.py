"""Render the host timing and frozen-policy plots directly from the archived measurements."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ROWS = [(cohort, rate) for cohort in ("MANTA", "Real-IAD") for rate in (250, 900, 1100)]
DEADLINES = (5, 10, 15, 20)
KEY = ["cohort", "rate", "deadline"]


def plot_host(data_path):
    samples = pd.read_csv(data_path)
    fig, ax = plt.subplots(figsize=(3.40, 1.65))
    fig.subplots_adjust(left=0.17, right=0.98, top=0.96, bottom=0.29)
    arms = [
        ("eager", "All five at once", "#4a5364", "--"),
        ("timer", "Product-specific stages", "#087e80", "-"),
    ]
    for arm, label, color, linestyle in arms:
        times = np.sort(samples.loc[samples.policy.eq(arm), "drain_ms"].to_numpy())
        if len(times) != 912 or not np.isfinite(times).all():
            raise ValueError(f"Expected 912 finite measurements for {arm}.")
        percentages = 100 * np.arange(1, len(times) + 1) / len(times)
        ax.step(np.r_[0, times], np.r_[0, percentages], where="post", label=label,
                linewidth=1.2, color=color, linestyle=linestyle)
        ax.plot(np.quantile(times, [0.5, 0.95]), [50, 95], linestyle="none", marker="o",
                markersize=3.9, markeredgecolor="white", markeredgewidth=0.45, color=color)
    ax.set(xlim=(0, 15), ylim=(0, 102), xticks=(0, 3, 6, 9, 12, 15),
           yticks=(0, 25, 50, 75, 95), xlabel="Time to last requested reply (ms)",
           ylabel="Trials finished (%)")
    ax.grid(axis="y", color="#dce1e5", linewidth=0.45)
    ax.set_axisbelow(True)
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(length=2.5, width=0.6, pad=2)
    ax.legend(frameon=False, loc="lower right", fontsize=7.5, borderaxespad=0.2,
              handlelength=1.8, labelspacing=0.3)
    return fig


def limit_status(row):
    if not row.qualified:
        return 0, "Fallback"
    if row.test_yield_ok and row.test_escape_ok:
        return 1, "Both"
    if row.test_yield_ok:
        return 2, "Escape"
    if row.test_escape_ok:
        return 3, "Yield"
    return 3, "Neither"


def plot_conditions(results):
    contrasts = pd.read_csv(results / "cost_intervals.csv").set_index(KEY + ["comparison"])
    selections = pd.read_csv(results / "heldout_selections.csv")
    selected = selections.loc[selections.scenario.eq("reference")].set_index(KEY)
    fig, axes = plt.subplots(1, 3, figsize=(6.55, 2.16),
                             gridspec_kw={"width_ratios": [1, 1.05, 1.10]})
    fig.subplots_adjust(left=0.154, right=0.997, bottom=0.205, top=0.886, wspace=0.067)
    titles = ("A  Gain over all five", "B  Gain over selected static", "C  Frozen limits on test")
    for ax, comparison in zip(axes[:2], ("all", "static")):
        gains = np.array([[100 * contrasts.loc[(cohort, rate, deadline, comparison), "benefit"]
                           for deadline in DEADLINES] for cohort, rate in ROWS])
        ax.imshow(gains, vmin=-1, vmax=15, cmap="Blues", interpolation="nearest", aspect="auto")
        for (i, j), gain in np.ndenumerate(gains):
            value = f"{gain:.1f}" if abs(gain) > 0.049 else "0"
            ax.text(j, i, value, ha="center", va="center", fontsize=8,
                    color="white" if gain > 9 else "#102338")
    statuses = [[limit_status(selected.loc[(cohort, rate, deadline)]) for deadline in DEADLINES]
                for cohort, rate in ROWS]
    colors = ListedColormap(["#e4e7e9", "#baddcd", "#f5c8a3", "#eab6cc"])
    axes[2].imshow([[code for code, _ in row] for row in statuses], cmap=colors,
                   vmin=0, vmax=3, interpolation="nearest", aspect="auto")
    for i, row in enumerate(statuses):
        for j, (_, label) in enumerate(row):
            axes[2].text(j, i, label, ha="center", va="center", fontsize=7.6, color="#22272b")
    for panel, (ax, title) in enumerate(zip(axes, titles)):
        ax.set_title(title, loc="left", fontsize=8.1, fontweight="bold", pad=4)
        ax.set_xticks(range(len(DEADLINES)), labels=DEADLINES)
        labels = [f"{rate:,}" for _, rate in ROWS] if panel == 0 else []
        ax.set_yticks(range(len(ROWS)), labels=labels)
        ax.tick_params(which="both", length=0, pad=2, labelsize=7.7)
        ax.set_xlabel("Deadline (ms)", fontsize=8, labelpad=2)
        for i in range(len(DEADLINES) - 1):
            ax.axvline(i + 0.5, color="white", linewidth=0.6)
        for i in range(len(ROWS) - 1):
            ax.axhline(i + 0.5, color="white", linewidth=1.8 if i == 2 else 0.6)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].text(-0.57, 1, "MANTA-Tiny", transform=axes[0].get_yaxis_transform(),
                 fontsize=7.6, ha="left", va="center")
    axes[0].text(-0.57, 4, "Real-IAD", transform=axes[0].get_yaxis_transform(),
                 fontsize=7.6, ha="left", va="center")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--format", choices=("png", "pdf", "svg"), default="png")
    parser.add_argument("--host-input", type=Path,
                        default=ROOT / "baseline/directcmp/host/inputs/selected_policy_host.csv.gz")
    parser.add_argument("--selection-results", type=Path, default=ROOT / "revision_v2/primary/results")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.6,
                         "axes.labelpad": 2.2, "pdf.fonttype": 42, "svg.fonttype": "none"})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures = {"selected_host_drain": plot_host(args.host_input),
               "adaptive_conditions": plot_conditions(args.selection_results)}
    for name, fig in figures.items():
        fig.savefig(args.output_dir / f"{name}.{args.format}", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
