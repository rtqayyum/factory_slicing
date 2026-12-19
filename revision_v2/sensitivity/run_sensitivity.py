"""Perturb three previously selected operating points without refitting the frozen rules.

Run after primary/study.py has made results/selected_rules.csv.
All reported differences use paired held-out image presentations.
"""
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path[:0] = [str(V2 / 'research'), str(V2 / 'primary')]

COHORTS = ('MANTA', 'Real-IAD')
BURN, SIZE, N_SEEDS = 500, 3500, 20
SEED0 = 741301
ANCHORS = ((900,10), (1100,10), (1100,20))
METRICS = ['yield_pct', 'escape_pct', 'bytes_part', 'timeout_pct', 'cost']
CONDITIONS = [
    ('nominal',         'Nominal link',             {}),
    ('capacity_low',    'Capacity 1 Mbit/s',        {'capacity': 1.0}),
    ('capacity_high',   'Capacity 4 Mbit/s',        {'capacity': 4.0}),
    ('loss_none',       'Erasure 0%',               {'loss': 0.0}),
    ('loss_high',       'Erasure 10%',              {'loss': 0.10}),
    ('poll_small',      'Poll 8 bytes',             {'poll_bytes': 8}),
    ('poll_large',      'Poll 64 bytes',            {'poll_bytes': 64}),
    ('compute_fast',    'Compute time ×0.5',        {'compute': 0.5}),
    ('compute_slow',    'Compute time ×2',          {'compute': 2.0}),
    ('demand_low',      'Demand ×0.5',             {'rate_factor': .5}),
    ('demand_high',     'Demand ×1.25',            {'rate_factor': 1.25}),
    ('arrivals_burst',  'Bursty arrivals',          {'arrival_pattern': 'burst'}),
    ('loss_burst',      'Part-correlated erasures', {'loss_pattern': 'burst'}),
]
DEFAULTS = {'capacity': 2.0, 'loss': 0.02, 'poll_bytes': 32, 'compute': 1.0,
            'rate_factor': 1.0, 'arrival_pattern': 'poisson', 'loss_pattern': 'independent'}


def perturb(trace, setting, seed):
    """Keep presentations, computation draws and erasure innovations paired."""
    s = DEFAULTS | setting
    changed = dict(trace)
    original = np.asarray(trace['arrival'], dtype=float)
    if s['arrival_pattern'] == 'burst':
        # Preserve exact first and last arrival. Alternating 20-gap blocks
        # locally compress/expand the same exponential gaps, mean span unchanged.
        gaps = np.diff(original)
        phase = np.random.default_rng(seed + 103).integers(0, 40)
        factor = np.where(((np.arange(len(gaps)) + phase) % 40) < 20, .25, 1.75)
        modulated = gaps * factor
        modulated *= gaps.sum()/modulated.sum()
        changed['arrival'] = np.r_[original[0], original[0] + np.cumsum(modulated)]
        np.testing.assert_allclose(changed['arrival'][-1], original[-1], atol=1e-8, rtol=0)
    else:
        changed['arrival'] = original / s['rate_factor']
    if s['loss_pattern'] == 'burst':
        # One state per presentation, shared by all its views. The losses
        # mark reports even if the queue later rejects them, as in independent loss.
        innovations = np.asarray(trace['uniform'])[:, 0]
        p_bad, stay_bad = s['loss'], .80
        enter_bad = p_bad * (1-stay_bad) / (1-p_bad)
        bad = np.empty(len(innovations), dtype=bool)
        bad[0] = innovations[0] < p_bad
        for k in range(1, len(innovations)):
            threshold = stay_bad if bad[k-1] else enter_bad
            bad[k] = innovations[k] < threshold
        changed['uniform'] = np.broadcast_to(np.where(bad, 0., 1.)[:, None],
                                             trace['uniform'].shape).copy()
    kwargs = {x: s[x] for x in ('capacity', 'loss', 'poll_bytes', 'compute')}
    return changed, kwargs


def counts(trace, result):
    s = slice(BURN, None)
    bad = np.asarray(trace['bad'][s], dtype=bool)
    state = np.asarray(result['state'][s])
    release = state == 1
    return {'good': (~bad).sum(), 'defective': bad.sum(), 'presentations': len(bad),
            'good_pass': ((~bad) & release).sum(), 'escapes': (bad & release).sum(),
            'timed_out': (state == 0).sum(), 'serialized': result['bytes'][s].sum()}


def stats(values):
    good, bad, n, gp, ep, timed, wire = values.T
    y, e, b, q = gp/good, ep/bad, wire/n, timed/n
    return np.stack((100*y, 100*e, b, 100*q, (1-y) + 5*e + .10*b/265 + .25*q), axis=1)


def summarize(runs, results):
    labels = ['good', 'defective', 'presentations', 'good_pass', 'escapes', 'timed_out', 'serialized']
    nr = runs['seed'].nunique()
    rng = np.random.default_rng(397022)
    index = rng.integers(0, nr, size=(4000, nr))
    endpoints, differences = [], []
    for (cohort, rate, deadline, scenario), frame in runs.groupby(['cohort','rate','deadline','scenario'], sort=False):
        bs = {}
        point = {}
        denominator = {}
        for arm, rows in frame.groupby('strategy', sort=False):
            rows = rows.sort_values('seed')
            a = rows[labels].to_numpy()
            if a.shape != (nr, len(labels)):
                raise ValueError(f'Missing seed in {cohort}, {scenario}, {arm}')
            point[arm] = stats(a.sum(axis=0, keepdims=True))[0]
            bs[arm] = stats(a[index].sum(axis=1))
            denominator[arm] = a[:, :3]
            endpoints.append({'cohort':cohort, 'rate':rate,'deadline':deadline, 'scenario':scenario, 'strategy':arm,
                              'arm':rows['arm'].iloc[0], **dict(zip(labels,a.sum(axis=0))),
                              **dict(zip(METRICS, point[arm]))})
        for arm in ('fixed', 'selected'):
            assert np.array_equal(denominator[arm], denominator['all'])
            delta = point[arm] - point['all']
            ci = np.percentile(bs[arm] - bs['all'], [2.5,97.5], axis=0)
            for k, m in enumerate(METRICS):
                differences.append({'cohort':cohort, 'rate':rate,'deadline':deadline, 'scenario':scenario, 'strategy':arm,
                                    'metric':m, 'difference':delta[k], 'lower95':ci[0,k],
                                    'upper95':ci[1,k]})
    frame=pd.DataFrame(endpoints)
    frame.to_csv(results/'endpoints.csv',index=False)
    rules=pd.read_csv(V2/'primary'/'results'/'selected_rules.csv')
    guard=frame[frame.strategy.eq('selected')].merge(rules.query("scenario == 'reference'")[
        ['cohort','rate','deadline','minimum_yield','maximum_escape','qualified']],
        on=['cohort','rate','deadline'],validate='many_to_one')
    guard['meets_frozen_yield']=guard.yield_pct.ge(100*guard.minimum_yield)
    guard['meets_frozen_escape']=guard.escape_pct.le(100*guard.maximum_escape)
    guard['meets_both']=guard.meets_frozen_yield & guard.meets_frozen_escape
    guard.to_csv(results/'frozen_limits.csv',index=False)
    contrasts = pd.DataFrame(differences)
    contrasts.to_csv(results/'paired_contrasts.csv', index=False)
    return contrasts


def plot(contrasts, results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':8.6,'font.family':'DejaVu Sans','pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
                         'ytick.major.size':0,'xtick.major.size':3})
    fig, axes = plt.subplots(1,2,sharey=True,figsize=(7.18,4.12),layout='constrained')
    y = np.arange(len(CONDITIONS))
    keys = [k for k,_,_ in CONDITIONS]
    order = {s:k for k,s in enumerate(keys)}
    for ax,deadline in zip(axes,(10,20)):
        ax.axvline(0,color='#444444',lw=.85)
        for i in (.5,2.5,4.5,6.5,8.5,10.5):
            ax.axhline(i,color='#e3e3e3',lw=.5,zorder=0)
        for arm, label, color, marker, dy in [('fixed','Fixed staging','#CB7236','o',-.13),
                                               ('selected','Frozen queue-aware rule','#176984','D',.13)]:
            a=contrasts[(contrasts.cohort=='Real-IAD')&(contrasts.rate==1100)&(contrasts.deadline==deadline)&(contrasts.metric=='cost')&
                        (contrasts.strategy==arm)].copy()
            a['row']=a.scenario.map(order)
            a=a.sort_values('row')
            xpos = a.difference.to_numpy()
            ax.hlines(y+dy,a.lower95,a.upper95,color=color,lw=1.0)
            ax.scatter(xpos,y+dy,s=17,c=color,edgecolors='white',linewidths=.4,
                       marker=marker,label=label,zorder=2)
        ax.set_title(f'Real-IAD, {deadline} ms',fontsize=9.5)
        ax.set_xlabel('Cost difference from all-five')
        ax.set_xlim(-.31,.018)
        ax.set_xticks([-.30,-.20,-.10,0])
        ax.grid(axis='x',color='#ededed',lw=.5)
        ax.spines['left'].set_visible(False)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y,labels=[title for _,title,_ in CONDITIONS]);axes[0].invert_yaxis()
    axes[0].set_ylim(len(CONDITIONS)-.45,-.55)
    handles,leglabels=axes[1].get_legend_handles_labels()
    axes[1].legend(handles,leglabels,loc='lower center',bbox_to_anchor=(.43,1.085),ncol=2,
                   frameon=False,fontsize=8,handlelength=.75,columnspacing=1.3)
    fig.savefig(results/'sensitivity.pdf',bbox_inches='tight',pad_inches=.025)
    plt.close(fig)


def main():
    from engine import make_trace,load_pool
    from study import run_arm,fit_orders,load_rules,prepare
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'results')
    args=parser.parse_args()
    results=args.output;results.mkdir(parents=True,exist_ok=True)
    rules=load_rules()
    rows=[]
    for cohort in COHORTS:
        pool=load_pool(cohort,stage='test',detector='boost')
        order=fit_orders(load_pool(cohort,stage='fit',detector='boost'))
        for rate,deadline in ANCHORS:
            selected=rules[(cohort,rate,deadline)]
            print(cohort,rate,deadline,'frozen nominal arm:',selected,flush=True)
            for k in range(N_SEEDS):
                seed=SEED0+k
                base=make_trace(pool,seed,rate,n=SIZE)
                prepared=prepare(base,pool,order,seed)
                for scenario, _, setting in CONDITIONS:
                    trace,opts=perturb(base,setting,seed)
                    cache={}
                    for strategy,arm in [('all','all'),('fixed','fixed'),('selected',selected)]:
                        if arm not in cache:
                            out=run_arm(trace,pool,order,arm,deadline,seed,prepared=prepared,**opts)
                            cache[arm]=counts(trace,out)
                        rows.append({'cohort':cohort,'rate':rate,'deadline':deadline,'scenario':scenario,
                                     'strategy':strategy,'arm':arm,'seed':seed,**cache[arm]})
    runs=pd.DataFrame(rows)
    runs.to_csv(results/'seed_counts.csv',index=False)
    contrasts=summarize(runs,results);plot(contrasts,results)
    print(f'{len(runs)} policy–scenario–seed records; {len(contrasts)} paired endpoint contrasts.')


if __name__=='__main__':
    main()
