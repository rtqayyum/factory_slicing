"""Reproduce the multi-deadline FIFO sweep using an unpacked validation archive."""
from argparse import ArgumentParser
from ctypes import CDLL, c_int, c_double, c_bool
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import tempfile
import numpy as np
import pandas as pd
from numpy.ctypeslib import ndpointer
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
N, WARM = 3500, 500
SEEDS = range(20)
LOADS = [250, 900, 1100]
DEADLINES = [5, 10, 15, 20]
ALL = [('eager',False,0), ('staged_immediate',False,0),
       ('staged_queued_0B',True,0), ('staged_queued_32B',True,32), ('staged_queued_64B',True,64)]
COUNTS = ['intact','defective','intact_released','defective_released','reports_requested',
          'polls_issued','polls_admitted','reports_sent','full_intact_releasable','full_defective_releasable']
COLS = ['cohort','seed','rate_parts_s','deadline_ms','calibration','cutoff','policy','poll_bytes']+COUNTS

def intact_arrays(d):
    views=d.pivot(index='idx',columns='camera',values='boost').sort_index()
    assert views.shape[1]==5 and views.notna().all().all()
    parts=d.drop_duplicates('idx').set_index('idx').loc[views.index]
    scores=np.ascontiguousarray(np.rint(views.to_numpy()*255),dtype='int32')
    return scores,parts

def calibrate(q,eps):
    candidates=np.flatnonzero(binom.cdf(np.arange(len(q)),len(q),eps)<=0.05)
    return int(np.sort(q)[candidates[-1]]) if len(candidates) else 0

def read_input(folder):
    pred=pd.read_csv(folder/'predictions.csv.gz').query("split=='random'")
    q,parts=intact_arrays(pred.query("stage=='test'"))
    qc,cal=intact_arrays(pred.query("stage=='cal'"))
    bad_cal=qc[cal.bad.to_numpy(dtype=bool)].sum(axis=1)
    cuts={k:calibrate(bad_cal,e) for k,e in [('pooled_1pct',0.01),('legacy_pooled_5pct',0.05)]}
    runtime=pd.read_csv(folder/'runtime.csv.gz')
    profiles={p:np.array([r.loc[r.camera==v,'ms'].to_numpy() for v in range(5)]) for p,r in runtime.groupby('product')}
    schedules=pd.read_csv(folder/'schedules.csv').query("split=='random'").set_index('product')
    assert (schedules.cut==cuts['legacy_pooled_5pct']).all()
    return q,parts.bad.to_numpy(),parts['product'].to_numpy(),profiles,schedules,cuts

def load_library(path):
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(HERE/'queue.cpp'),'-o',str(path)],check=True)
    lib=CDLL(str(path))
    f=lib.simulate
    def ptr(dtype): return ndpointer(dtype=dtype,flags='C_CONTIGUOUS')
    f.argtypes=[c_int,c_int,c_double,c_int,c_bool,c_int,ptr('float64'),ptr('int32'),ptr('float64'),
                ptr('uint8'),ptr('uint8'),ptr('int32'),ptr('float64'),ptr('int64')]
    f.restype=c_int
    return f

def trace(params,seed,rate):
    q,bad,products,profiles,schedules,cuts=params
    rng=np.random.default_rng(30011+seed)
    ids=rng.integers(len(bad),size=N)
    p=products[ids]
    arr=np.cumsum(rng.exponential(1000/rate,N))
    success=(rng.random((N,5))>=0.02).astype('uint8')
    ii=rng.integers(0,16,(N,5))
    rt=np.empty((N,5))
    for prod in np.unique(p):
        sel=p==prod
        rt[sel]=profiles[prod][np.arange(5),ii[sel]]
    sched=schedules.loc[p]
    return arr,q[ids],rt,success,bad[ids].astype('uint8'),sched.timer_mask.to_numpy('int32'),sched.timer_fraction.to_numpy('float64')

def calculate(key,data,simulate):
    cohort,seed,rate=key
    params=data[cohort]
    arr,scores,rt,success,bad,bits,timer=trace(params,seed,rate)
    eager=np.full(N,31,'int32')
    no_timer=np.zeros(N)
    rows=[]
    for calibration,cut in params[-1].items():
        for d in DEADLINES:
            for name,shared,poll in ALL:
                out=np.zeros(len(COUNTS),'int64')
                first=eager if name=='eager' else bits
                frac=no_timer if name=='eager' else timer
                if simulate(N,WARM,d,poll,shared,cut,arr,scores,rt,success,bad,first,frac,out):
                    raise ValueError('Unauthorized release or packet accounting mismatch')
                rows.append([cohort,seed,rate,d,calibration,cut,name,poll,*out])
    return rows

def verify(frame,root):
    anchor=pd.read_csv(root/'audit2026/networkcost/request_cost_seed.csv')
    anchor['arm']=np.where(anchor.policy=='eager','eager',np.where(anchor.control_service=='published_free_trigger',
                       'staged_immediate','staged_queued_'+anchor.request_bytes.astype(str)+'B'))
    archive_cols=['good','bad','released','escaped','messages','polls','polls_admitted','transmitted']
    compare=anchor.drop_duplicates(['cohort','seed','arm']).set_index(['cohort','seed','arm'])[archive_cols].sort_index()
    subset=frame.query("rate_parts_s==900 and deadline_ms==10 and calibration=='legacy_pooled_5pct'")
    check=subset.set_index(['cohort','seed','policy'])[COUNTS[:8]].sort_index()
    assert compare.index.to_list()==check.index.to_list()
    np.testing.assert_array_equal(compare.to_numpy(),check.to_numpy())

def summarize(df,output):
    keys=['cohort','calibration','rate_parts_s','deadline_ms']
    group_keys=keys+['policy']
    for key in ['intact','defective']:
        df[key+'_pct']=100*df[key+'_released']/df[key]
    df['bytes_per_part']=(53*df.reports_sent+df.poll_bytes*df.polls_admitted)/(df.intact+df.defective)
    base=df[df.policy=='eager'].set_index(keys+['seed']).sort_index()
    diff=df[df.policy!='eager'].copy().set_index(keys+['seed'])
    for k in ['intact_pct','defective_pct','bytes_per_part']:
        diff['delta_'+k]=diff[k]-base[k].reindex(diff.index)
    diff=diff.reset_index()
    w=np.random.default_rng(661).integers(20,size=(10000,20))
    grouped=diff.groupby(group_keys)
    summaries=[]
    for i,(key,g) in enumerate(grouped):
        g=g.sort_values('seed')
        assert list(g.seed)==list(SEEDS)
        eager=base.loc[key[:-1]].sort_index()
        summary=dict(zip(group_keys,key))
        summary.update(seeds=len(g),presentations=int(g.intact.sum()+g.defective.sum()),
                      intact_presentations=int(g.intact.sum()),defective_presentations=int(g.defective.sum()))
        for arm,dat in [('staged',g),('eager',eager)]:
            for endpoint in ['intact','defective']:
                summary[f'{arm}_{endpoint}_released']=int(dat[endpoint+'_released'].sum())
                summary[f'{arm}_{endpoint}_pct']=100*dat[endpoint+'_released'].sum()/dat[endpoint].sum()
            summary[arm+'_B_per_part']=dat.bytes_per_part.mean()
        for k in ['intact_pct','defective_pct','bytes_per_part']:
            delta=g['delta_'+k].to_numpy()
            low,high=np.quantile(delta[w].mean(1),[.025,.975])
            summary.update({f'delta_{k}':delta.mean(),f'{k}_lo95':low,f'{k}_hi95':high})
        summaries.append(summary)
    result=pd.DataFrame(summaries)
    # A joint conditional interval for all deadline, load, cohort, cost and calibration contrasts.
    piv=diff.pivot(index='seed',columns=group_keys,values='delta_intact_pct').sort_index()
    centered=piv-piv.mean()
    se=piv.std(ddof=1)/np.sqrt(len(piv))
    active=se>0
    # Multinomial bootstrap counts exactly equal the resampled-seed mean operation.
    counts=np.stack([np.bincount(row,minlength=len(piv)) for row in w])
    max_t=(np.abs((counts@centered.loc[:,active].to_numpy())/len(piv))/se[active].to_numpy()).max(axis=1)
    crit=np.quantile(max_t,0.95)
    ci=pd.DataFrame({'joint_lo95':piv.mean()-crit*se,'joint_hi95':piv.mean()+crit*se,
                     'joint_bootstrap_critical_value':crit}).reset_index()
    result=result.merge(ci,on=group_keys,validate='one_to_one')
    result['both_staged_point_targets']=(result.staged_intact_pct>=95)&(result.staged_defective_pct<=1)
    result['both_eager_point_targets']=(result.eager_intact_pct>=95)&(result.eager_defective_pct<=1)
    result.to_csv(output/'queue_conditions.csv',index=False,float_format='%.10g')
    df.to_csv(output/'queue_seed_counts.csv.gz',index=False,float_format='%.12g')
    return result

def main():
    ap=ArgumentParser(description=__doc__); ap.add_argument('archive_root',type=Path)
    ap.add_argument('--workers',type=int,default=3); ap.add_argument('--output',type=Path,default=HERE)
    args=ap.parse_args();root=args.archive_root;output=args.output;output.mkdir(parents=True,exist_ok=True)
    arc=root/'review_inputs/inspection_study'
    data={cohort:read_input(folder) for cohort,folder in [('MANTA',arc/'results'),('Real-IAD',arc/'realiad/results')]}
    keys=[(dataset,seed,r) for dataset in data for seed in SEEDS for r in LOADS]
    with tempfile.TemporaryDirectory() as td:
        simulate=load_library(Path(td)/'queue.so')
        with ThreadPoolExecutor(args.workers) as executor:
            rows=[row for batch in executor.map(lambda k:calculate(k,data,simulate),keys) for row in batch]
    frame=pd.DataFrame(rows,columns=COLS)
    verify(frame,root)
    out=summarize(frame,output)
    print(f"{len(frame)} seed cells, {len(out)} paired conditions; all 10-ms archive anchor counts match.",flush=True)

if __name__=='__main__':
    main()
