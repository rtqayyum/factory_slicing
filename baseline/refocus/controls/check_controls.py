"""Paired operating-point, baseline and synthetic traffic controls."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def pairs(frame, left, right, count, yield_count, sent_bytes, parts, seed="seed"):
    group = frame.set_index(["policy", seed]).sort_index()
    lhs, rhs = group.loc[left], group.loc[right]
    assert lhs.index.equals(rhs.index) and lhs[count].equals(rhs[count]) and lhs[parts].equals(rhs[parts])
    lhs_rate = 100 * lhs[yield_count] / lhs[count]
    rhs_rate = 100 * rhs[yield_count] / rhs[count]
    du = lhs_rate - rhs_rate
    db = lhs[sent_bytes] / lhs[parts] - rhs[sent_bytes] / rhs[parts]
    bootstrap = np.random.default_rng(661).integers(0, len(lhs), (10000, len(lhs)))
    y_lo, y_hi = np.percentile(du.to_numpy()[bootstrap].mean(axis=1), [2.5, 97.5])
    return dict(seeds=len(du), presentations_per_arm=lhs[parts].sum(), intact_per_arm=lhs[count].sum(),
                left_yield_pct=100*lhs[yield_count].sum()/lhs[count].sum(),
                right_yield_pct=100*rhs[yield_count].sum()/rhs[count].sum(),
                left_bytes_per_part=lhs[sent_bytes].sum()/lhs[parts].sum(),
                right_bytes_per_part=rhs[sent_bytes].sum()/rhs[parts].sum(),
                yield_delta_pp=du.mean(), yield_95_lo=y_lo, yield_95_hi=y_hi,
                bytes_delta_per_part=db.mean())


def anchors():
    raw = pd.read_csv(HERE / "inputs/request_cost_seed.csv")
    costs = []
    for (cohort, ctrl, size), block in raw.groupby(["cohort", "control_service", "request_bytes"]):
        stats = pairs(block, "timer", "eager", "good", "released", "total_serialized_bytes", "n")
        costs.append(dict(cohort=cohort, access=ctrl, poll_B=size, **stats))
    cost = pd.DataFrame(costs)
    cost.to_csv(HERE / "control_cost.csv", index=False)
    base = pd.read_csv(HERE / "inputs/seed_results.csv")
    base["bytes"] = 53 * base.transmitted
    controls = []
    for cohort, block in base.groupby("dataset"):
        for left, right in [("selected", "eager"), ("global_design", "eager"),
                            ("selected", "global_design"), ("selected", "selected_feedback")]:
            stats = pairs(block, left, right, "good", "released", "bytes", "n")
            controls.append(dict(cohort=cohort, left=left, right=right, **stats))
    controls = pd.DataFrame(controls)
    controls.to_csv(HERE / "scheduling_baselines.csv", index=False)
    common = controls[controls.left.eq("selected") & controls.right.eq("eager")].merge(
        cost[cost.access.eq("published_free_trigger")], on="cohort")
    for field in ["yield_delta_pp","bytes_delta_per_part"]:
        assert np.allclose(common[field+"_x"], common[field+"_y"], rtol=0, atol=1e-10)
    return cost


def traffic():
    d = pd.read_csv(HERE / "inputs/independent_traffic_trial.csv.gz")
    d = d[d.policy.isin(["staged", "eager"]) & d.traffic_kind.ne("poisson")].copy()
    d["intact_pct"] = 100*d.good_pass/d.good_n
    d["bytes_per_part"] = d.bytes_sent / (d.good_n+d.bad_n)
    assert (d.good_n+d.bad_n).eq(1200).all()
    grid = ["cohort", "capacity_mbps", "rate_parts_s", "deadline_ms", "poll_bytes", "seed"]
    pivot = d.pivot(index=grid, columns=["traffic_kind","policy"], values=["intact_pct","bytes_per_part","good_n"])
    assert len(pivot)==96*24 and not pivot.isna().any().any()
    index = np.random.default_rng(72411).integers(0, 24, (10000,24))
    rows = []
    for deadline in [0, 5, 10, 15, 20]:
        part = pivot if deadline==0 else pivot[pivot.index.get_level_values("deadline_ms")==deadline]
        differences = {}
        den = int(part["good_n"]["mild_iid"]["eager"].sum())
        for law in ["mild_iid", "mild_correlated"]:
            assert (part["good_n"][law]["staged"]==part["good_n"]["mild_iid"]["eager"]).all()
            for metric in ["intact_pct","bytes_per_part"]:
                delta = (part[metric][law]["staged"] - part[metric][law]["eager"]).groupby("seed").mean()
                differences[(metric, law)] = delta
        for metric in ["intact_pct","bytes_per_part"]:
            iid = differences[(metric,"mild_iid")]
            corr = differences[(metric,"mild_correlated")]
            x = (corr-iid).to_numpy()
            lo, hi = np.percentile(x[index].mean(axis=1),[2.5,97.5])
            rows.append(dict(deadline_ms=("all" if deadline==0 else deadline), metric=metric,
                             conditions=len(part)//24,seeds=24,presentations_per_arm_per_law=len(part)*1200,
                             intact_per_arm_per_law=den,iid_staged_minus_eager=iid.mean(),
                             persistent_staged_minus_eager=corr.mean(), interaction=x.mean(),
                             interaction_95_lo=lo,interaction_95_hi=hi))
    pd.DataFrame(rows).to_csv(HERE / "gap_dependence.csv",index=False)


def chart(cost):
    labels = ["Immediate", "FIFO, 0 B", "FIFO, 32 B", "FIFO, 64 B"]
    fig, axes = plt.subplots(1,2,figsize=(7.8,2.8), layout="constrained")
    colors = {"MANTA":"#9D421F", "Real-IAD":"#126984"}
    for cohort, block in cost.groupby("cohort"):
        block = block.sort_values(["access","poll_B"])
        x = np.arange(4)+(-.06 if cohort=="MANTA" else .06)
        colorspec = colors[cohort]
        y = block.yield_delta_pp
        axes[0].errorbar(x,y,yerr=[y-block.yield_95_lo,block.yield_95_hi-y],fmt="o-",lw=1.5,
                         ms=4, color=colorspec, label=cohort,capsize=3)
        axes[1].plot(x,-block.bytes_delta_per_part, "o-", lw=1.5, ms=4,color=colorspec)
    axes[0].set(ylabel="Staged − all five (percentage points)", title="Timely good-part yield")
    axes[1].set(ylabel="All five − staged (bytes per part)", title="Serialized bytes saved")
    for ax in axes:
        ax.axhline(0,color="#454545", lw=.7)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis="y",color="#eeeeee")
        ax.set_axisbelow(True)
        ax.set_xticks(range(4),labels,rotation=16)
        ax.tick_params(labelsize=8)
    axes[0].legend(frameon=False,loc="lower left",fontsize=8)
    fig.savefig(HERE / "control_cost.pdf")
    plt.close(fig)


if __name__=="__main__":
    chart(anchors())
    traffic()
