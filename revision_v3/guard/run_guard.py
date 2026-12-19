"""Paired cluster confidence screen for the frozen reporting-policy library."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
V2=Path(os.environ.get('V2_ROOT', HERE.parents[1]/'revision_v2'))
sys.path[:0]=[str(V2/'primary'),str(V2/'research'),str(V2/'audit')]
from study import CANDIDATES, STATIC, COHORTS, RATES, DEADLINES, REFERENCE, fit_orders, prepare, run_arm, metrics
from engine import load_pool,make_trace
from yield_ceiling import upper_yield

DEV_SEEDS=tuple(range(310000,310048))
TEST_GROUPS={'primary':tuple(range(20)), 'fresh':tuple(range(320000,320020))}
N,DROP=3500,500
ABS_Y,ABS_E,REL_Y,REL_E=.5,.05,.02,.005
KEY=['cohort','rate','deadline']
F=['n','good','bad','gr','br','to','nbytes']
K=len(CANDIDATES)
MARGINS=('min_yield','max_escape','relative_yield','relative_escape')
REL_STRUCT=np.zeros((K,4),bool)
REL_STRUCT[0,2:]=True
assert CANDIDATES[0]=='all'

def execute(job):
    stage,cohort,rate,seed,pool,orders,arms=job
    t=make_trace(pool,seed,rate,n=N)
    previous=prepare(t,pool,orders,seed)
    out=[]
    for d in DEADLINES:
        for arm in arms.get((cohort,rate,d),()):
            r=run_arm(t,pool,orders,arm,d,seed,previous)
            z=metrics(t,r,drop=DROP)
            out.append(dict(stage=stage,cohort=cohort,rate=rate,deadline=d,arm=arm,seed=seed,**{f:z[f] for f in F}))
    return out

def simulate(stage,seeds,pools,order,arms,workers):
    jobs=[(stage,c,r,i,pools[c],order[c],arms) for c in COHORTS for r in RATES for i in seeds
          if any(arms.get((c,r,d)) for d in DEADLINES)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows=[row for group in pool.map(execute,jobs) for row in group]
    return pd.DataFrame(rows)

def count_metrics(a):
    n,g,b,gr,br,to,nb=np.moveaxis(a,-1,0)
    Y,E=gr/g,br/b
    if np.any(g<=0) or np.any(b<=0):raise ValueError('Missing truth class.')
    J=1-Y+REFERENCE[0]*E+REFERENCE[1]*nb/(n*265)+REFERENCE[2]*to/n
    return Y,E,J

def margins(a):
    y,e,_=count_metrics(a)
    baseline_y=y[...,0,None];baseline_e=e[...,0,None]
    return np.stack([y-ABS_Y,ABS_E-e,y-baseline_y+REL_Y,baseline_e-e+REL_E],axis=-1)

def bounds(dev,boot_draws):
    """One jointly resampled seed-id retains dependence across cells and rules."""
    nseeds=len(DEV_SEEDS)
    rng=np.random.default_rng(789105)
    weights=rng.multinomial(nseeds,[1/nseeds]*nseeds,size=boot_draws)
    maxima=np.full(boot_draws,-np.inf)
    cells={}
    for key,g in dev.groupby(KEY):
        gs=list(CANDIDATES)
        arr=np.stack([g[g.arm.eq(arm)].set_index('seed').loc[list(DEV_SEEDS),F].to_numpy() for arm in gs],axis=1)
        assert arr.shape==(nseeds,K,len(F))
        assert np.all(arr[:,0:1,:3]==arr[:,:,:3])
        total=arr.sum(axis=0);theta=margins(total)
        # Counts, not per-seed percentages, are pooled in every draw.
        b=(weights@arr.reshape(nseeds,-1)).reshape(boot_draws,K,len(F))
        bm=margins(b)
        se=np.std(bm,axis=0,ddof=1)
        regular=(se>1e-12)&~REL_STRUCT
        # Approximate distribution of the MAXIMUM upward estimation error.
        maxima=np.maximum(maxima,np.max((bm[:,regular]-theta[regular])/se[regular],axis=1))
        cells[key]=(theta,se,regular,total)
    critical=float(np.quantile(maxima,.95,method='higher'))
    result=[]
    for key,(theta,se,regular,total) in cells.items():
        lower=theta-critical*se
        lower[REL_STRUCT]=theta[REL_STRUCT]
        # An empirically invariant, nonstructural endpoint is not certified by
        # a zero bootstrap SE. A self-comparison is exactly zero by construction.
        unknown=~regular&~REL_STRUCT
        lower[unknown]=np.nan
        Y,E,J=count_metrics(total)
        for i,arm in enumerate(CANDIDATES):
            row=dict(zip(KEY,key),arm=arm,development_yield=Y[i],development_escape=E[i],J=J[i],
                     point_pass=bool((theta[i]>=-1e-12).all()),bound_pass=bool((lower[i]>=-1e-12).all()))
            for j,metric in enumerate(MARGINS):
                row[metric+'_margin']=theta[i,j];row[metric+'_lower']=lower[i,j]
            result.append(row)
    return pd.DataFrame(result),critical

def choose(dev,ceils,limits,arch):
    rows=[]
    for c in COHORTS:
      for r in RATES:
       for d in DEADLINES:
        group=dev[(dev.cohort==c)&(dev.rate==r)&(dev.deadline==d)].set_index('arm')
        envelope_fail=ceils[c]<ABS_Y
        ym,em=limits[(c,r,d)]
        old=arch[(arch.cohort==c)&(arch.rate==r)&(arch.deadline==d)].iloc[0]
        rows.append(dict(cohort=c,rate=r,deadline=d,screen='archived_point',library='full',
                         arm=old.arm,qualified=bool(old.qualified),fallback_reason='' if old.qualified else 'no_admission',
                         numerical_ymin=old.minimum_yield,numerical_emax=old.maximum_escape))
        for screening in ['point','bound']:
         for lib,arms in [('full',CANDIDATES),('static',STATIC)]:
            ok=[] if envelope_fail else [arm for arm in arms if group.loc[arm,screening+'_pass']]
            arm=min(ok,key=lambda a:(group.loc[a,'J'],arms.index(a))) if ok else 'all'
            rows.append(dict(cohort=c,rate=r,deadline=d,screen=screening,library=lib,arm=arm,qualified=bool(ok),
                             fallback_reason='' if ok else ('erasure_ceiling' if envelope_fail else 'no_admission'),
                             numerical_ymin=ym,numerical_emax=em))
    return pd.DataFrame(rows)

def evaluation(test,choices):
    g=test.groupby(['stage']+KEY+['arm'])[F].sum().reset_index()
    Y,E,J=count_metrics(g[F].to_numpy())
    g['yield']=Y;g['escape']=E;g['J']=J
    merged=choices.merge(g,on=KEY+['arm'],validate='many_to_many')
    base=g[g.arm.eq('all')][['stage']+KEY+['yield','escape']].rename(columns={'yield':'test_y5','escape':'test_e5'})
    merged=merged.merge(base,on=['stage']+KEY,validate='many_to_one')
    merged['meets_frozen_numbers']=(merged['yield']>=merged.numerical_ymin)&(merged['escape']<=merged.numerical_emax)
    merged['meets_absolute_and_relative']=(merged['yield']>=ABS_Y)&(merged['escape']<=ABS_E)&(
        merged['yield']>=merged.test_y5-REL_Y)&(merged['escape']<=merged.test_e5+REL_E)
    return merged

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers',type=int,default=3)
    ap.add_argument('--output',type=Path,default=HERE/'results')
    args=ap.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    pool={c:load_pool(c,'design','boost') for c in COHORTS}
    order={c:fit_orders(load_pool(c,'fit','boost')) for c in COHORTS}
    ceils={c:upper_yield(p['scores'][p['bad']==0],p['cut'],.02) for c,p in pool.items()}
    arms={(c,r,d):CANDIDATES if ceils[c]>=ABS_Y else ('all',) for c in COHORTS for r in RATES for d in DEADLINES}
    development=simulate('development',DEV_SEEDS,pool,order,arms,args.workers)
    development.to_csv(out/'development_seeds.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    available=development[development.cohort.isin([c for c in COHORTS if ceils[c]>=ABS_Y])]
    guarded,crit=bounds(available,10000)
    guarded.to_csv(out/'development_bounds.csv',index=False)
    totals=development[development.arm.eq('all')].groupby(KEY)[F].sum()
    y,e,_=count_metrics(totals.to_numpy())
    limits={k:(max(ABS_Y,yy-REL_Y),min(ABS_E,ee+REL_E)) for k,yy,ee in zip(totals.index,y,e)}
    old=pd.read_csv(V2/'primary/results/selected_rules.csv').query("scenario=='reference'")
    selected=choose(guarded,ceils,limits,old)
    assert (guarded.bound_pass<=guarded.point_pass).all()
    assert selected[(selected.screen=='bound') & (selected.cohort=='MANTA')].qualified.sum()==0
    selected.to_csv(out/'frozen_choices.csv',index=False)
    print('Frozen selections:',selected.groupby(['screen','library']).qualified.sum().to_dict(),'critical',crit,flush=True)
    dims={key:tuple(dict.fromkeys(['all']+list(g.arm))) for key,g in selected.groupby(KEY)}
    tests={c:load_pool(c,'test','boost') for c in COHORTS}
    for c in COHORTS:
        ids=[set(load_pool(c,split)['ids']) for split in ['fit','design','cal','test']]
        assert all(not (a&b) for i,a in enumerate(ids) for b in ids[i+1:])
    test=pd.concat([simulate(stage,seeds,tests,order,dims,args.workers) for stage,seeds in TEST_GROUPS.items()],ignore_index=True)
    test.to_csv(out/'test_seeds.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    evaluated=evaluation(test,selected);evaluated.to_csv(out/'evaluation.csv',index=False)
    sums=[]
    for key,g in evaluated.groupby(['stage','screen','library']):
        a=g[g.qualified]
        sums.append(dict(zip(['stage','screen','library'],key),admitted=len(a),pass_frozen=int(a.meets_frozen_numbers.sum()),
                         pass_test_relative=int(a.meets_absolute_and_relative.sum()),switches=int(a.arm.str.contains('free|busy').sum())))
    print(pd.DataFrame(sums).to_string(index=False))
    meta=dict(development_seed_range=[DEV_SEEDS[0],DEV_SEEDS[-1]],bootstrap_resamples=10000,one_sided_max_critical=crit,
              test_seed_ranges={k:[v[0],v[-1]] for k,v in TEST_GROUPS.items()},design_ceilings=ceils,summary=sums)
    (out/'summary.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':main()
