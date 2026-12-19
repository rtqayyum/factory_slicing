"""Run development selection and paired held-out evaluation. No test data enter selection."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from study import *
from engine import load_pool,make_trace

OUT=HERE/'results'
KEY=['cohort','rate','deadline']
COUNTS=['n','good','bad','gr','br','to','nbytes','high']

def evaluate(pool,orders,seed,rate,arms,deadlines=DEADLINES):
    trace=make_trace(pool,seed,rate,n=N)
    prepared=prepare(trace,pool,orders,seed)
    results=[]
    for deadline in deadlines:
        for arm in arms[deadline]:
            res=run_arm(trace,pool,orders,arm,deadline,seed,prepared)
            results.append(dict(rate=rate,deadline=deadline,seed=seed,arm=arm,**metrics(trace,res)))
    return results

def run_stage(stage,seeds,rule_map,workers,pools,orders):
    jobs=[(cohort,rate,seed) for cohort in COHORTS for rate in RATES for seed in seeds]
    def run_one(job):
        cohort,rate,seed=job
        rows=evaluate(pools[cohort],orders[cohort],seed,rate,rule_map[(cohort,rate)])
        return [dict(cohort=cohort,**x) for x in rows]
    with ThreadPoolExecutor(max_workers=workers) as workers:
        frame=pd.DataFrame([r for rows in workers.map(run_one,jobs) for r in rows])
    frame.to_csv(OUT/(stage+'_seeds.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    return frame

def choose(dev):
    grouped=summarize_counts(dev.groupby(KEY+['arm'])[COUNTS].sum()).reset_index()
    rows=[]
    for key,c in grouped.groupby(KEY):
        c=c.set_index('arm')
        for scen,w in SCENARIOS.items():
            frozen,ok,ym,em=select(c,w,scen=='strict_95_1')
            stat,okstat,_,_=select(c,w,scen=='strict_95_1',STATIC)
            rows.append(dict(zip(KEY,key),scenario=scen,arm=frozen,qualified=ok,static_arm=stat,
                static_qualified=okstat,minimum_yield=ym,maximum_escape=em,development_cost=cost(c.loc[frozen],w)))
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--summarize-only',action='store_true');args=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.summarize_only:
        dev=pd.read_csv(OUT/'development_seeds.csv.gz',float_precision='round_trip');test=pd.read_csv(OUT/'test_seeds.csv.gz',float_precision='round_trip')
        choices=choose(dev)
    else:
        orders={};devp={};testp={};metadata={}
        for c in COHORTS:
            fit=load_pool(c,'fit','boost');devp[c]=load_pool(c,'design','boost');testp[c]=load_pool(c,'test','boost')
            sets=[set(x['ids']) for x in [fit,devp[c],testp[c]]]
            assert all(not (a&b) for a,b in combinations(sets,2))
            orders[c]=fit_orders(fit)
            metadata[c]={'fit':len(sets[0]),'design':len(sets[1]),'test':len(sets[2]),'orders':orders[c]}
        (OUT/'partition_and_order.json').write_text(json.dumps(metadata,indent=2)+'\n')
        arms={(c,r):{d:CANDIDATES for d in DEADLINES} for c in COHORTS for r in RATES}
        dev=run_stage('development',DEV_SEEDS,arms,args.workers,devp,orders)
        choices=choose(dev)
        choices.to_csv(OUT/'selected_rules.csv',index=False)
        print('Froze',len(choices),'condition/weight selections before test replay.',flush=True)
        for c in COHORTS:
            for r in RATES:
                for d in DEADLINES:
                    cells=choices.query('cohort==@c and rate==@r and deadline==@d')
                    arms[c,r][d]=tuple(dict.fromkeys((*STATIC,*EXTRA,*cells.arm,*cells.static_arm)))
        test=run_stage('test',TEST_SEEDS,arms,args.workers,testp,orders)
    import report
    report.analyze(dev,test,choices)
    if not args.summarize_only:
        import latencies
        latencies.main()
    print('Completed development, paired test and table/figure generation.',flush=True)

if __name__=='__main__':main()
