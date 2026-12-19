"""Recompute the two supporting summaries from paired seed counters."""
from pathlib import Path

import numpy as np
import pandas as pd


INPUT = Path(__file__).resolve().parent / 'inputs'


def summarize_busy():
    parts = pd.read_csv(INPUT / 'busy_counts.csv.gz')
    assert len(parts) == 480
    count = parts.intact + parts.defective
    parts['timely_good_pct'] = 100 * parts.intact_released / parts.intact
    parts['bytes_per_part'] = (53 * parts.reports_sent + parts.poll_bytes * parts.polls_admitted) / count
    parts['polls_per_part'] = parts.polls_issued / count
    parts['sent_reports_per_part'] = parts.reports_sent / count
    key = ['cohort', 'rate_parts_s', 'deadline_ms', 'policy', 'cutoff']
    outcomes = ['timely_good_pct', 'bytes_per_part', 'polls_per_part', 'sent_reports_per_part']
    assert parts.groupby(key).size().eq(20).all()
    result = parts.groupby(key)[outcomes].mean().reset_index()
    result.to_csv(INPUT / 'busy_two_wave.csv', index=False, float_format='%.9g')


def summarize_cadence():
    parts = pd.read_csv(INPUT / 'cadence_counts.csv.gz')
    group = ['calibration_pct', 'tasks_per_panel', 'cohort', 'deadline_ms']
    rows, replicates = [], []
    draw = np.random.default_rng(723411).integers(24, size=(10000,24))
    for key, cell in parts.groupby(group):
        eager = cell.loc[cell.policy == 'eager'].set_index('seed').sort_index()
        staged = cell.loc[cell.policy == 'staged'].set_index('seed').sort_index()
        assert len(eager) == 24 and eager.index.equals(staged.index)
        for name in ['good_n', 'defective_n', 'cutoff']:
            assert eager[name].equals(staged[name])
        good = eager.good_n.to_numpy()
        total = good.sum() + eager.defective_n.sum()
        difference = (staged.good_pass - eager.good_pass).to_numpy()
        replicates.append(100*difference[draw].sum(axis=1)/good[draw].sum(axis=1))
        rows.append(dict(zip(group, key)) | {
            'cutoff': eager.cutoff.iloc[0], 'seeds': len(eager),
            'all5_bytes_per_task': eager.bytes.sum() / total,
            'stage_bytes_per_task': staged.bytes.sum() / total,
            'wire_byte_saving_pct': 100*(1-staged.bytes.sum()/eager.bytes.sum()),
            'all5_good_yield_pct': 100*eager.good_pass.sum()/good.sum(),
            'stage_good_yield_pct': 100*staged.good_pass.sum()/good.sum(),
            'stage_yield_gain_pp': 100*difference.sum()/good.sum(),
        })
    summary = pd.DataFrame(rows)
    center = summary.stage_yield_gain_pp.to_numpy()
    boots = np.column_stack(replicates)
    spread = boots.std(axis=0, ddof=1)
    variable = spread > 1e-12
    standardized = np.abs((boots[:, variable]-center[variable])/spread[variable])
    radius = np.quantile(standardized.max(axis=1), .95)*spread
    summary['gain_simul_low95'] = center - radius
    summary['gain_simul_high95'] = center + radius
    selected = summary.query('calibration_pct == 5 and deadline_ms == 10').drop(columns='calibration_pct')
    selected.to_csv(INPUT / 'recorded_cadence.csv', index=False, float_format='%.9g')


if __name__ == '__main__':
    summarize_busy()
    summarize_cadence()
