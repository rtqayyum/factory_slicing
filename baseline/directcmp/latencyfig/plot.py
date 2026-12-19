"""Plot timely release and decision times for identical replayed presentations."""
import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


COHORTS = {"MANTA": "MANTA-Tiny", "Real-IAD": "Real-IAD"}
POLICIES = {"eager": "All five", "staged": "Staged"}
DEADLINES = (5, 10, 15, 20)
RATES = (250, 900, 1100)
COLORS = {"eager": "#144F78", "staged": "#B4482E"}
STYLES = {"eager": "-", "staged": "--"}


def style():
    matplotlib.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8.3,
        'axes.titlesize': 9.5, 'axes.titleweight': 'bold', 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.edgecolor': '#65747D', 'axes.linewidth': .65,
        'xtick.color': '#384952', 'ytick.color': '#384952', 'xtick.labelsize': 8,
        'ytick.labelsize': 8, 'legend.frameon': False, 'pdf.fonttype': 42,
    })


def arm_metrics(data, arm, good, deadline):
    state = data[arm + '_state']
    tm = data[arm + '_command_ms']
    assert tm.shape == good.shape == state.shape == (20, 3000)
    assert np.all(np.isfinite(tm)) and tm.min() >= 0 and tm.max() <= deadline + 1e-6
    assert np.isin(state, [0, 1, 2]).all()
    assert np.allclose(tm[state == 0], deadline, rtol=0, atol=1e-6)
    assert not np.any((state == 1) & ~data['full_pass'].astype(bool))
    assert not np.any((state == 2) & data['full_pass'].astype(bool))
    return {
        'mean_command_ms': np.mean(tm, dtype='float64'),
        'median_command_ms': np.median(tm),
        'p95_command_ms': np.quantile(tm, .95),
        'timeout_pct': 100 * np.mean(state == 0),
        'good_yield_pct': 100 * np.sum((state == 1) & good) / good.sum(),
    }


def quantile(x, p):
    return np.quantile(x, p) if len(x) else np.nan


def compute(inputs):
    counts, common_rows, curves = [], [], []
    for cohort in COHORTS:
        for rate in RATES:
            for deadline in DEADLINES:
                with np.load(inputs / 'raw' / f'{cohort}_{rate}_{deadline}.npz') as data:
                    good = ~data['defect'].astype(bool)
                    assert np.isin(data['defect'], [0, 1]).all() and np.isin(data['full_pass'], [0, 1]).all()
                    keys = dict(cohort=cohort, rate_parts_s=rate, deadline_ms=deadline)
                    for arm in POLICIES:
                        metrics = arm_metrics(data, arm, good, deadline)
                        counts.append(dict(**keys, policy=arm, **metrics))
                        if rate == 1100:
                            release = (data[arm + '_state'] == 1) & good
                            times = np.sort(data[arm + '_command_ms'][release])
                            for elapsed in np.linspace(0, deadline, 201):
                                n = np.searchsorted(times, elapsed, side='right')
                                curves.append(dict(**keys, policy=arm, elapsed_ms=elapsed, good_released_by_time=n, labeled_good=good.sum(), good_released_pct=100 * n / good.sum()))
                            assert np.isclose(curves[-1]['good_released_pct'], metrics['good_yield_pct'])
                    first, second = (data[arm + '_state'] == 1 for arm in POLICIES)
                    shared = good & first & second
                    diff = (data['staged_command_ms'][shared].astype('float64') -
                            data['eager_command_ms'][shared].astype('float64'))
                    values = dict(n_good=good.sum(), common_good_releases=shared.sum(),
                                  all_five_only_good=(good & first & ~second).sum(),
                                  staged_only_good=(good & ~first & second).sum(),
                                  unresolved_or_held_by_both=(good & ~first & ~second).sum())
                    assert sum(values[k] for k in list(values)[1:]) == values['n_good']
                    for arm in POLICIES:
                        tm = data[arm + '_command_ms'][shared]
                        values[arm + '_common_good_p50_ms'] = quantile(tm, .5)
                        values[arm + '_common_good_p95_ms'] = quantile(tm, .95)
                    values['mean_paired_common_good_diff_ms'] = np.mean(diff) if len(diff) else np.nan
                    values['median_paired_common_good_diff_ms'] = quantile(diff, .5)
                    values['p95_paired_common_good_diff_ms'] = quantile(diff, .95)
                    values['staged_faster_among_common_pct'] = 100 * np.mean(diff < 0) if len(diff) else np.nan
                    common_rows.append(dict(**keys, **values))
    return pd.DataFrame(counts), pd.DataFrame(common_rows), pd.DataFrame(curves)


def save(fig, path):
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight', pad_inches=.035)
    fig.savefig(path.with_suffix('.png'), dpi=180, bbox_inches='tight', pad_inches=.035)
    plt.close(fig)


def release_figure(curves, output):
    fig, axs = plt.subplots(2, 4, figsize=(7.45, 3.72), sharey=True)
    fig.subplots_adjust(left=.088, right=.979, bottom=.18, top=.85,
                        hspace=.47, wspace=.22)
    for row, (cohort, display) in enumerate(COHORTS.items()):
        for col, deadline in enumerate(DEADLINES):
            ax = axs[row, col]
            part = curves[(curves.cohort == cohort) & (curves.deadline_ms == deadline)]
            for arm, name in POLICIES.items():
                curve = part[part.policy == arm]
                ax.plot(curve.elapsed_ms, curve.good_released_pct, color=COLORS[arm],
                        ls=STYLES[arm], lw=1.85, label=name)
                ax.plot(deadline, curve.good_released_pct.iloc[-1], 'o' if arm=='eager' else 's',
                        ms=3.8, color=COLORS[arm], clip_on=False)
            ax.set(xlim=(0, deadline*1.014), ylim=(-3, 103),
                   xticks=[0, deadline / 2, deadline], yticks=[0, 25, 50, 75, 100])
            ax.set_xticklabels([f'{x:g}' for x in (0, deadline/2, deadline)])
            ax.grid(axis='y', color='#d8dee1', linewidth=.55)
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(f'{deadline} ms deadline', pad=5)
            if col == 0:
                ax.set_ylabel(display + '\ngood parts released (%)')
    fig.text(.54, .066, 'Time since encoded views became available (ms)', ha='center', fontsize=8.6)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc='upper center',
               ncol=2, bbox_to_anchor=(.54, 1.03), fontsize=8.8)
    save(fig, output/'good_release_over_time')


def decision_figure(counts, output):
    fig, axs = plt.subplots(2, 2, figsize=(7.10, 3.85), sharex=True, constrained_layout=False)
    fig.subplots_adjust(left=.109, right=.985, bottom=.17, top=.79, hspace=.29, wspace=.36)
    for row, (cohort, display) in enumerate(COHORTS.items()):
        ax, ax2 = axs[row]
        q = counts[(counts.cohort == cohort) & (counts.rate_parts_s == 1100)]
        for arm, label in POLICIES.items():
            part = q[q.policy == arm].sort_values('deadline_ms')
            dx = -.16 if arm == 'eager' else .16
            ax.plot(part.deadline_ms + dx, part.median_command_ms, color=COLORS[arm], marker='o',
                    ls=STYLES[arm], label=label, lw=1.55, ms=3.5)
            ax.plot(part.deadline_ms + dx, part.p95_command_ms, color=COLORS[arm], marker='^',
                    ls=':', lw=1.15, ms=3.9)
            ax2.plot(part.deadline_ms, part.timeout_pct, color=COLORS[arm], ls=STYLES[arm],
                     marker='o' if arm=='eager' else 's', lw=1.6, ms=3.8)
        ax.set(ylabel=display + '\ndecision time (ms)', ylim=(-.4, 21), yticks=[0, 5, 10, 15, 20])
        ax2.set(ylabel='Timeout holds (%)', ylim=(-2,102), yticks=[0, 25, 50, 75, 100])
        for sub in (ax,ax2):
            sub.set(xticks=DEADLINES, xlim=(4,21))
            sub.grid(axis='y',color='#d8dee1',linewidth=.55)
            sub.set_axisbelow(True)
            if row:
                sub.set_xlabel('Deadline (ms)')
    axs[0,0].set_title('Decision time for all arrivals',pad=6)
    axs[0,1].set_title('Parts held at timeout',pad=6)
    handles = [Line2D([0],[0],color=COLORS[k],ls=STYLES[k],lw=1.7,label=v) for k,v in POLICIES.items()]
    handles += [Line2D([0],[0],color='#46535b',ls='none',marker='o',ms=4.0,label='Median'),
                Line2D([0],[0],color='#46535b',ls=':',marker='^',ms=4.0,label='95th percentile')]
    fig.legend(handles=handles,ncol=4,loc='upper center',bbox_to_anchor=(.52,1.035),fontsize=8.4,columnspacing=1.25)
    save(fig,output/'decision_time_and_timeout')


def check_inputs(counts, common, inputs):
    summary = pd.read_csv(inputs/'summary.csv')
    paired = pd.read_csv(inputs/'paired.csv')
    keys = ['cohort','rate_parts_s','deadline_ms']
    merged = counts.merge(summary, on=keys+['policy'], validate='one_to_one', suffixes=('_check','_source'))
    assert len(merged) == 48
    for metric in ['median_command_ms','mean_command_ms','p95_command_ms','timeout_pct']:
        np.testing.assert_allclose(merged[metric+'_check'], merged[metric+'_source'], atol=1e-4,rtol=1e-6)
    m = common.merge(paired, on=keys,validate='one_to_one',suffixes=('_check','_source'))
    assert len(m)==24
    for metric in ['median_paired_common_good_diff_ms','p95_paired_common_good_diff_ms']:
        np.testing.assert_allclose(m[metric+'_check'],m[metric+'_source'],atol=1e-4,rtol=1e-6,equal_nan=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    counts, common, curves = compute(args.input)
    check_inputs(counts, common, args.input)
    for name, x in [('activity_check',counts), ('matched_good_latency',common), ('good_release_curves',curves)]:
        x.to_csv(args.output/(name+'.csv'),index=False,float_format='%.8g')
    style()
    release_figure(curves,args.output)
    decision_figure(counts,args.output)
    receipt=dict(cells=24,policy_cells=48,seeds_per_cell=20,presentations_per_seed=3000,
                 checked_all_raw_state_bounds=True,checked_full_detector_consistency=True,
                 checked_timeouts_at_deadline=True,checked_raw_against_summary_and_paired_quantiles=True)
    (args.output/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__ == '__main__':
    main()
