"""Rebuild communication/decision comparisons from the paired five-camera FIFO replay."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
KEYS = ["calibration", "cohort", "rate_parts_s", "deadline_ms"]
DEADLINES = [5, 10, 15, 20]
RATES = [250, 900, 1100]
COHORTS = ["MANTA", "Real-IAD"]
STAGED = "staged_queued_32B"
SCENARIOS = {"legacy_pooled_5pct": 5, "pooled_1pct": 1}


def read_paired_counts():
    raw = pd.read_csv(INPUTS / "queue_seed_counts.csv.gz")
    archive = pd.read_csv(INPUTS / "queue_conditions.csv")
    assert len(raw) == 4800 and len(archive) == 192
    assert (raw.reports_requested >= raw.reports_sent).all()
    assert (raw.polls_issued >= raw.polls_admitted).all()
    assert (raw.intact_released <= raw.full_intact_releasable).all()
    assert (raw.defective_released <= raw.full_defective_releasable).all()
    raw["n"] = raw.intact + raw.defective
    assert (raw.n == 3000).all()
    raw["B"] = 53 * raw.reports_sent + raw.poll_bytes * raw.polls_admitted
    np.testing.assert_allclose(raw.B / raw.n, raw.bytes_per_part)
    raw["yield_pct"] = 100 * raw.intact_released / raw.intact
    key = KEYS + ["seed"]
    eager = raw[raw.policy == "eager"].set_index(key).sort_index()
    staged = raw[raw.policy == STAGED].set_index(key).sort_index()
    assert staged.index.equals(eager.index) and len(staged) == 48 * 20
    for col in ["n", "intact", "defective", "cutoff", "full_intact_releasable", "full_defective_releasable"]:
        np.testing.assert_array_equal(eager[col], staged[col])
    assert (eager.polls_admitted == 0).all() and (staged.poll_bytes == 32).all()
    paired = pd.concat([eager.add_prefix("eager_"), staged.add_prefix("staged_")], axis=1).reset_index()
    arc = archive[archive.policy == STAGED].set_index(KEYS)
    return paired, arc


def traffic_intervals(paired, resamples):
    # One bootstrap index matrix shared across all 48 condition-specific byte effects.
    from collections import namedtuple
    Bounds = namedtuple("Bounds", "center lower upper")
    shapes = paired.pivot(index="seed", columns=KEYS, values=["eager_B", "staged_B"])
    eager = shapes["eager_B"].to_numpy()
    staged = shapes["staged_B"].to_numpy()
    assert np.array_equal(shapes.index, np.arange(20))
    estimates = 100 * (1 - staged.mean(axis=0) / eager.mean(axis=0))
    counts = np.stack([np.bincount(row, minlength=20) for row in resamples])
    bootstrap = 100 * (1 - (counts @ staged) / (counts @ eager))
    sd = bootstrap.std(axis=0, ddof=1)
    assert (sd > 0).all()
    critical = np.quantile((abs(bootstrap - estimates) / sd).max(axis=1), .95)
    bounds = Bounds(estimates, estimates - critical * sd, estimates + critical * sd)
    return pd.DataFrame(dict(zip(bounds._fields, bounds)), index=shapes["eager_B"].columns), critical


def make_tables():
    paired, arc = read_paired_counts()
    draws = np.random.default_rng(661).integers(20, size=(10000, 20))
    byte_intervals, critical = traffic_intervals(paired, draws)
    rows = []
    for key, g in paired.groupby(KEYS, sort=True):
        g = g.sort_values("seed")
        cal, cohort, load, deadline = key
        assert list(g.seed) == list(range(20))
        benchmark = arc.loc[key]
        n = g.eager_n.sum()
        n_good, n_bad = g.eager_intact.sum(), g.eager_defective.sum()
        rec = dict(calibration=cal, scenario_pct=SCENARIOS[cal], cohort=cohort, rate_parts_s=load,
                   deadline_ms=deadline, cutoff=g.eager_cutoff.iloc[0], paired_seeds=len(g),
                   presentations=n, intact=n_good, defective=n_bad)
        for arm in ["eager", "staged"]:
            dat = g.filter(like=arm + "_").rename(columns=lambda s: s.removeprefix(arm + "_"))
            metrics = dict(released_intact=dat.intact_released.sum(), released_defective=dat.defective_released.sum(),
                           intact_yield_pct=100 * dat.intact_released.sum() / n_good,
                           defective_pass_pct=100 * dat.defective_released.sum() / n_bad,
                           requested_reports_per_part=dat.reports_requested.sum() / n,
                           sent_reports_per_part=dat.reports_sent.sum() / n,
                           issued_polls_per_part=dat.polls_issued.sum() / n,
                           sent_polls_per_part=dat.polls_admitted.sum() / n,
                           B_per_part=dat.B.sum() / n)
            rec.update({arm + "_" + k: v for k, v in metrics.items()})
            np.testing.assert_allclose(metrics["B_per_part"], benchmark[arm + "_B_per_part"], atol=1e-6)
            np.testing.assert_allclose(metrics["intact_yield_pct"], benchmark[arm + "_intact_pct"])
            np.testing.assert_allclose(metrics["defective_pass_pct"], benchmark[arm + "_defective_pct"])
        gain = g.staged_yield_pct - g.eager_yield_pct
        rec["yield_gain_pp"] = gain.mean()
        rec["yield_joint_lo95_pp"] = benchmark.joint_lo95
        rec["yield_joint_hi95_pp"] = benchmark.joint_hi95
        if benchmark.joint_lo95 > 0:
            rec["yield_comparison"] = "higher"
        elif benchmark.joint_hi95 < 0:
            rec["yield_comparison"] = "lower"
        else:
            rec["yield_comparison"] = "unresolved"
        np.testing.assert_allclose(rec["yield_gain_pp"], benchmark.delta_intact_pct, atol=1e-7)
        # Decomposition: byte difference equals avoided report traffic minus transmitted polling cost.
        rec["avoided_response_B_per_part"] = 53 * (rec["eager_sent_reports_per_part"] - rec["staged_sent_reports_per_part"])
        rec["followup_cost_B_per_part"] = 32 * rec["staged_sent_polls_per_part"]
        rec["net_B_saved_per_part"] = rec["eager_B_per_part"] - rec["staged_B_per_part"]
        rec["savings_pct"] = 100 * rec["net_B_saved_per_part"] / rec["eager_B_per_part"]
        bounds = byte_intervals.loc[key]
        rec["savings_joint_lo95_pct"] = bounds.lower
        rec["savings_joint_hi95_pct"] = bounds.upper
        rec["seeds_saving_B"] = (g.staged_B < g.eager_B).sum()
        np.testing.assert_allclose(rec["savings_pct"], bounds.center)
        np.testing.assert_allclose(rec["net_B_saved_per_part"], -benchmark.delta_bytes_per_part)
        np.testing.assert_allclose(rec["net_B_saved_per_part"], rec["avoided_response_B_per_part"] - rec["followup_cost_B_per_part"])
        rows.append(rec)
    cells = pd.DataFrame(rows)
    assert len(cells) == 48
    cells.to_csv(HERE / "shared_link_cells.csv", index=False, float_format="%.10g")
    report = cells.groupby("deadline_ms").agg(
        matched_cells=("deadline_ms", "size"),
        saving_bytes=("savings_pct", lambda x: (x > 0).sum()),
        saving_bytes_joint95=("savings_joint_lo95_pct", lambda x: (x > 0).sum()),
        supported_higher_yield=("yield_comparison", lambda x: (x == "higher").sum()),
        supported_lower_yield=("yield_comparison", lambda x: (x == "lower").sum()),
        unresolved_yield=("yield_comparison", lambda x: (x == "unresolved").sum()),
        min_savings_pct=("savings_pct", "min"), max_savings_pct=("savings_pct", "max"),
        min_yield_gain_pp=("yield_gain_pp", "min"), max_yield_gain_pp=("yield_gain_pp", "max"))
    report.to_csv(HERE / "deadline_summary.csv", float_format="%.10g")
    print(report.to_string(), "\nBootstrap byte-family critical value:", critical)
    return cells


def make_figure(cells, scenario):
    colors = {"higher": "#b3d9cd", "lower": "#f5d6bf", "unresolved": "#edf0f2"}
    ramp = LinearSegmentedColormap.from_list("saving", ["#f7fafb", "#97c6df", "#4c91bb"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.0,
                         "pdf.fonttype": 42, "axes.edgecolor": "#243643", "text.color": "#152936"})
    fig, axes = plt.subplots(1, 2, figsize=(7.35, 3.53), layout=None)
    fig.subplots_adjust(left=.17, right=.98, bottom=.23, top=.79, wspace=.1)
    fig.suptitle(f"{scenario}% pooled detector-calibration scenario", x=.50, y=.99,
                 fontsize=11, fontweight="bold", color="#152936")
    names = [f"{cohort}  {rate:,}/s" for cohort in COHORTS for rate in RATES]
    data = cells[cells.scenario_pct == scenario].set_index(["cohort", "rate_parts_s", "deadline_ms"])
    for k, ax in enumerate(axes):
        ax.set(xlim=(-.5, 3.5), ylim=(5.5, -.5), xticks=np.arange(4), yticks=np.arange(6))
        ax.set_xticklabels([f"{d} ms" for d in DEADLINES])
        ax.set_yticklabels(names if k == 0 else [])
        ax.tick_params(axis="both", length=0, pad=4)
        ax.spines[:].set_visible(False)
        title = "Transmitted bytes saved (%)" if k == 0 else "Timely intact-release gain (pp)"
        ax.set_title(title, pad=6, fontsize=10, weight="bold")
        for row, (cohort, rate) in enumerate((cohort, rate) for cohort in COHORTS for rate in RATES):
            for col, deadline in enumerate(DEADLINES):
                p = data.loc[cohort, rate, deadline]
                if k == 0:
                    color, label = ramp(p.savings_pct / 60), f"{p.savings_pct:.2f}"
                else:
                    color = colors[p.yield_comparison]
                    value = p.yield_gain_pp
                    label = f"{value:+.2f}" if abs(value) >= .005 else ("0.00" if value == 0 else "≈0")
                ax.add_patch(Rectangle((col - .5, row - .5), 1, 1, facecolor=color,
                                       edgecolor="white", linewidth=1.3))
                ax.text(col, row, label, ha="center", va="center", fontsize=9)
        ax.axhline(2.5, color="#435762", linewidth=1)
    labels = {"higher": "Higher yield", "lower": "Lower yield", "unresolved": "Interval includes zero"}
    fig.legend(handles=[Patch(facecolor=c, label=labels[q]) for q, c in colors.items()], loc="lower center",
               ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(.50,.045), handlelength=1)
    fig.text(.5,.012, "Yield colors use simultaneous 95% intervals across the archived 192-contrast grid.",
             fontsize=7.3, ha="center", color="#405562")
    for ext in ["pdf", "png"]:
        fig.savefig(HERE / f"tradeoff_{scenario}pct.{ext}", dpi=200, bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


if __name__ == "__main__":
    results = make_tables()
    for scenario in [5, 1]:
        make_figure(results, scenario)
