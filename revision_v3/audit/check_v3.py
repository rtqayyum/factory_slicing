"""Independent checks from per-seed counters. Does not call the V3 selectors or link engine."""
import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
V3=HERE.parent
KEY=['cohort','rate','deadline']
SUMS=['n','good','bad','gr','br','to','nbytes']
METRICS=['min_yield','max_escape','relative_yield','relative_escape']
STATIC=['all','fixed','greedy']
ARMS=STATIC+[f'{g}_{side}_{x}' for g in ['fixed','greedy'] for side in ['busy','free'] for x in [10,30,60]]
TOL=3e-10

def match(a,b):
    np.testing.assert_allclose(a,b,atol=TOL,rtol=1e-9,equal_nan=True)

def check_pairing(df,idx):
    assert not df.duplicated(idx+['arm']).any()
    denominators=df.groupby(idx)[['n','good','bad']].nunique()
    assert (denominators==1).all().all()
    assert (df.good+df.bad==df.n).all() and (df.gr<=df.good).all() and (df.br<=df.bad).all()
    assert (df.gr+df.br+df.to<=df.n).all() and (df[SUMS]>=0).all().all()

def pooled(a):
    y=a[...,3]/a[...,1];e=a[...,4]/a[...,2]
    return y,e,1-y+5*e+.10*a[...,6]/(265*a[...,0])+.25*a[...,5]/a[...,0]

def margins(a):
    y,e,_=pooled(a)
    return np.stack([y-.5,.05-e,y-y[...,0:1]+.02,e[...,0:1]-e+.005],axis=-1)

def read(path):return pd.read_csv(path)

def audit_guard(v2):
    root=V3/'guard/results'
    dev=read(root/'development_seeds.csv.gz')
    check_pairing(dev,KEY+['seed'])
    test=read(root/'test_seeds.csv.gz')
    check_pairing(test,['stage']+KEY+['seed'])
    assert sorted(dev.seed.unique())==list(range(310000,310048))
    for stage,ids in [('primary',range(20)),('fresh',range(320000,320020))]:
        assert sorted(test.loc[test.stage==stage,'seed'].unique())==list(ids)
    archive=read(v2/'audit/yield_ceiling.csv')
    ceils=archive.query("stage=='design' and detector=='boost' and erasure_probability==.02").set_index('cohort').upper_good_yield
    assert set(dev.query("cohort=='MANTA'").arm)=={'all'} and ceils['MANTA']<.50<ceils['Real-IAD']
    scored=read(root/'development_bounds.csv').set_index(KEY+['arm']).sort_index()
    frozen=read(root/'frozen_choices.csv')
    assert len(frozen)==120 and not frozen.duplicated(KEY+['screen','library']).any()
    historical=read(v2/'primary/results/selected_rules.csv').query("scenario=='reference'").set_index(KEY).sort_index()
    controls=frozen.query("screen=='archived_point'").set_index(KEY).sort_index()
    pd.testing.assert_index_equal(controls.index,historical.index)
    np.testing.assert_array_equal(controls[['arm','qualified']],historical[['arm','qualified']])
    match(controls[['numerical_ymin','numerical_emax']],historical[['minimum_yield','maximum_escape']])
    crit_info=json.loads((root/'summary.json').read_text())
    expected=crit_info['one_sided_max_critical']
    # Independent reconstruction of the common paired bootstrap. Compute pooled
    # denominators once per bootstrap/arm, separately from the estimator code.
    nseed=48; draws=10000
    weight=np.random.default_rng(789105).multinomial(nseed,[1/nseed]*nseed,draws)
    maxerr=np.full(draws,-np.inf)
    checked=0
    for key,c in dev.groupby(KEY):
        tested=c.groupby('arm')[SUMS].sum()
        y5,e5,_=pooled(tested.loc['all'].to_numpy())
        yreq=max(.5,y5-.02); ereq=min(.05,e5+.005)
        picks=frozen
        for col,x in zip(KEY,key):picks=picks[picks[col]==x]
        if ceils[key[0]]<.5:
            active=picks[picks.screen!='archived_point']
            assert (active.arm=='all').all() and (~active.qualified).all() and (active.fallback_reason=='erasure_ceiling').all()
            continue
        assert set(tested.index)==set(ARMS)
        count=np.stack([c[c.arm==arm].sort_values('seed')[SUMS].values for arm in ARMS],axis=1)
        ctr=count.sum(axis=0)
        obs=margins(ctr); val=pooled(ctr)[2]
        reps=(weight@count.reshape(nseed,-1)).reshape(draws,len(ARMS),len(SUMS))
        sim=margins(reps); se=sim.std(axis=0,ddof=1)
        ok=se>1e-12; ok[0,2:]=False
        maxerr=np.maximum(maxerr,((sim-obs)[...,ok]/se[ok]).max(axis=-1))
        lower=np.full_like(obs,np.nan);lower[ok]=obs[ok]-se[ok]*expected;lower[0,2:]=obs[0,2:]
        sub=scored.loc[key].loc[ARMS]
        for j,m in enumerate(METRICS):
            match(sub[m+'_margin'],obs[:,j]);match(sub[m+'_lower'],lower[:,j])
        match(sub.J,val)
        for sc,x in [('point',obs),('bound',lower)]:
            for lib,order in [('full',ARMS),('static',STATIC)]:
                keep=[j for j,arm in enumerate(ARMS) if arm in order and np.all(x[j]>=-1e-12)]
                exp=ARMS[min(keep,key=lambda j:(val[j],j))] if keep else 'all'
                row=picks.query('screen==@sc and library==@lib').iloc[0]
                assert row.arm==exp and row.qualified==bool(keep)
                match([row.numerical_ymin,row.numerical_emax],[yreq,ereq])
        checked+=len(ARMS)
    match(np.quantile(maxerr,.95,method='higher'),expected)
    evals=read(root/'evaluation.csv')
    totals=test.groupby(['stage']+KEY+['arm'])[SUMS].sum()
    for r in evals.rename(columns={'yield':'timely_yield'}).itertuples(index=False):
        d=tuple(getattr(r,k) for k in KEY)
        y,e,j=pooled(totals.loc[(r.stage,*d,r.arm)].values)
        y5,e5,_=pooled(totals.loc[(r.stage,*d,'all')].values)
        np.testing.assert_array_equal([getattr(r,k) for k in SUMS],totals.loc[(r.stage,*d,r.arm)].values)
        match([y,e,j,y5,e5],[r.timely_yield,r.escape,r.J,r.test_y5,r.test_e5])
        assert r.meets_frozen_numbers==bool(y>=r.numerical_ymin and e<=r.numerical_emax)
        assert r.meets_absolute_and_relative==bool(y>=.5 and e<=.05 and y-y5>=-.02 and e-e5<=.005)
    return {'real_iad_candidate_cells':checked,'guard_selections_and_archived_controls':len(frozen),
            'guard_heldout_comparisons':len(evals),'simultaneous_bootstrap_draws':draws,
            'critical_value':float(expected)}


def audit_frontier(v2):
    root = V3 / 'pareto/results'
    counts = read(v2 / 'primary/results/development_seeds.csv.gz').groupby(KEY + ['arm'])[SUMS].sum()
    design = read(root / 'design_frontier.csv').set_index(KEY)
    regions = read(root / 'weight_regions.csv').set_index(KEY)
    summaries = read(root / 'frontier_summary.csv').set_index(KEY)
    for key, group in design.groupby(level=KEY):
        endpoints = counts.loc[key].loc[ARMS]
        selected = group.set_index('arm').loc[ARMS]
        objectives, lines = [], []
        for n, good, bad, gr, br, timeout, nbytes in endpoints.itertuples(index=False, name=None):
            vector = (Fraction(good-gr,good), Fraction(br,bad), Fraction(nbytes,n), Fraction(timeout,n))
            hold, escape, size, late = vector
            objectives.append(vector)
            lines.append((hold + size/2650 + late/4, escape))
        points = np.array(objectives, dtype=float)
        match(points, selected[['hold','escape','bytes_per_part','timeout']].values)
        dominates = (points[:,None,:] <= points[None,:,:]).all(2) & (points[:,None,:] < points[None,:,:]).any(2)
        np.testing.assert_array_equal(~dominates.any(0), selected.nondominated)
        lower_y = max(Fraction(1,2), 1-objectives[0][0]-Fraction(1,50))
        upper_e = min(Fraction(1,20), objectives[0][1]+Fraction(1,200))
        eligible = [i for i,(h,e,_,_) in enumerate(objectives) if 1-h >= lower_y and e <= upper_e]
        np.testing.assert_array_equal(selected.point_eligible, [i in eligible for i in range(len(ARMS))])
        summary = summaries.loc[key]
        assert len(eligible) == summary.n_eligible and (~dominates.any(0)).sum()==summary.n_nondominated
        if not eligible:
            assert key not in regions.index and summary.n_weight_regions==0
            continue
        part = regions.loc[[key]].sort_values('beta_lower')
        assert len(part)==summary.n_weight_regions
        previous = Fraction(0)
        for interval in part.itertuples():
            lower = Fraction(interval.lower_exact)
            upper = None if interval.upper_exact=='inf' else Fraction(interval.upper_exact)
            assert lower==previous and (upper is None or lower < upper)
            winner = ARMS.index(interval.arm)
            def cost(index, weight):
                constant, slope = lines[index]
                return constant + slope * weight
            # Linear differences achieve their extrema at endpoints. At infinity
            # the claimed winner must also have minimal slope.
            assert winner in eligible
            exact = min(eligible, key=lambda i: (cost(i,lower),i))
            assert ARMS[exact]==interval.arm_at_exact_lower
            for i in eligible:
                assert cost(winner,lower)<=cost(i,lower)
                if upper is None:
                    assert lines[winner][1]<=lines[i][1]
                else:
                    assert cost(winner,upper)<=cost(i,upper)
            previous = upper
        assert previous is None
    example = read(root / 'heldout_example.csv').set_index('arm')
    raw = read(root / 'heldout_example_seeds.csv.gz')
    check_pairing(raw,['seed'])
    sums = raw.groupby('arm')[SUMS].sum().loc[example.index]
    np.testing.assert_array_equal(sums,example[SUMS])
    y,e,_=pooled(sums.values)
    match(np.column_stack([y,e,sums.nbytes/sums.n,sums.to/sums.n]),
          example[['timely_yield','escape','bytes_per_part','timeout']])
    return {'frontier_points':len(design),'weight_intervals':len(regions),'weight_example_arms':len(example)}


def dispatch_endpoints(counts):
    n, good, bad, gr, br, timeout, nbytes, starts, high = np.moveaxis(counts,-1,0)
    y, e, cost = pooled(counts[...,:7])
    return np.stack((100*y,100*e,nbytes/n,100*timeout/n,cost,100*starts/n,100*high/n),axis=-1)


def audit_dispatch():
    root = V3/'dispatch/results'
    raw = read(root/'dispatch_seeds.csv.gz')
    assert sorted(raw.seed.unique())==list(range(20))
    idx = ['deadline','command_bytes','command_path_ms','role','seed']
    assert not raw.duplicated(idx).any()
    assert (raw.groupby(['deadline','seed'])[['n','good','bad']].nunique()==1).all().all()
    assert (raw[['dispatches','polls','high']].le(raw.n,axis='index')).all().all()
    assert raw.loc[raw.command_bytes==0,'dispatches'].eq(0).all()
    fields = ['yield_pct','escape_pct','bytes_per_part','timeout_pct','cost','dispatch_pct','high_pct']
    cells = read(root/'dispatch_cells.csv').set_index(['deadline','command_bytes','path_ms','comparison'])
    contrasts = read(root/'dispatch_contrasts.csv').set_index(['deadline','command_bytes','path_ms','comparison'])
    records = raw.set_index(idx).sort_index()
    indices = np.random.default_rng(421901).integers(0,20,(6000,20))
    for key,group in cells.groupby(level=list(cells.index.names)):
        deadline,size,path,comparison=key
        streams=[]
        for role,label in [('dynamic','queue_switch'),('static','selected_static')]:
            remote = role=='dynamic' or comparison=='both_dispatched'
            arm = records.loc[(deadline,size if remote else 0,path if remote else 0,role)]
            assert list(arm.index)==list(range(20))
            arr = arm[SUMS+['dispatches','high']].values
            empirical=dispatch_endpoints(arr.sum(0))
            match(empirical,group.set_index('role').loc[label,fields].astype(float))
            streams.append((empirical,dispatch_endpoints(arr[indices].sum(1))))
        delta=streams[0][0]-streams[1][0]
        interval=np.percentile(streams[0][1]-streams[1][1],[2.5,97.5],axis=0)
        reported=contrasts.loc[[key]].set_index('metric').loc[fields]
        match(np.column_stack([delta,interval.T]),reported[['delta','lo','hi']])
    return {'dispatch_arm_seed_records':len(raw),'dispatch_comparison_endpoints':len(contrasts)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v2-root',type=Path,default=V3.parent/'revision_v2')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result={**audit_guard(args.v2_root),**audit_frontier(args.v2_root),**audit_dispatch()}
    content=json.dumps(result,indent=2)+'\n'
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(content)
    print(content,end='')

if __name__=='__main__':
    main()
