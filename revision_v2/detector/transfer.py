"""Transfer the frozen reporting schedules and view ordering across calibrated score sources."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"primary"))
from study import COHORTS, RATES, DEADLINES, TEST_SEEDS, DROP, N, prepare, run_arm, REFERENCE
from engine import load_pool, make_trace

SCORERS=("boost","compact","corner")
ARMS=("all","fixed","selected")
COUNTERS=("n","good","bad","gr","br","to","bytesum","mssum")
OUT=HERE/"outputs"


def read_source(cohort,scorer):
    parts={s:load_pool(cohort,s,scorer) for s in ("fit","design","cal","test")}
    sets={s:set(x["ids"]) for s,x in parts.items()}
    assert all(len(v)==len(parts[s]["ids"]) for s,v in sets.items())
    for a,v in sets.items():
        assert all(not (v & other) for b,other in sets.items() if a!=b)
    test=parts["test"]
    bad=test["bad"].astype(bool)
    sums=test["scores"].sum(1)
    cut=test["cut"]
    assert all(x["cut"]==cut for x in parts.values())
    passed=sums<cut
    first=(test["masks"][:,None] & (1<<np.arange(5)))!=0
    first_upper=(test["scores"]*first).sum(1)+255*(5-first.sum(1))
    early=first_upper<cut
    assert not (early & ~passed).any()
    row=dict(cohort=cohort,scorer=scorer,cutoff=cut,
             **{f"{s}_n":len(v) for s,v in sets.items()},cal_defects=int(parts["cal"]["bad"].sum()),
             good_n=int((~bad).sum()),defect_n=int(bad.sum()),test_auc=roc_auc_score(bad,sums),
             full_good_yield=passed[~bad].mean(),full_escape=passed[bad].mean(),
             min_views_release=5-(cut-1)//255 if cut else 6,
             initial_good_certified=int(early[~bad].sum()),initial_good_certified_fraction=early[~bad].mean())
    return test,row


def reduce_counts(data):
    n,g,b,rg,rb,z,byte,ms=np.moveaxis(data,-1,0)
    y,e,t,v=rg/g,rb/b,z/n,byte/n
    beta,gamma,lam=REFERENCE
    loss=(1-y)+beta*e+gamma*v/265+lam*t
    return np.stack([100*y,100*e,100*t,v,ms/n,loss],axis=-1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    primary=HERE.parent/"primary"/"results"
    saved=json.loads((primary/"partition_and_order.json").read_text())
    rules=pd.read_csv(primary/"selected_rules.csv").query("scenario=='reference'").set_index(["cohort","rate","deadline"])
    assert len(rules)==24
    tables={};metadata=[]
    for cohort in COHORTS:
        for scorer in SCORERS:
            test,row=read_source(cohort,scorer)
            metadata.append(row);tables[cohort,scorer]=test
            orig=tables[cohort,"boost"]
            for k in ("ids","bad","masks","timers","names","profiles","indices"):
                assert np.array_equal(test[k],orig[k])
    pd.DataFrame(metadata).to_csv(OUT/"score_sources.csv",index=False)

    def one(job):
        cohort,rate,seed=job
        orders=saved[cohort]["orders"]
        base=tables[cohort,"boost"]
        trace=make_trace(base,seed,rate,n=N)
        schedules=prepare(trace,base,orders,seed)
        bad=trace["bad"][DROP:].astype(bool)
        rows=[]
        for scorer in SCORERS:
            pool=tables[cohort,scorer]
            trace["scores"]=pool["scores"][trace["ids"]]
            for deadline in DEADLINES:
                policy=rules.loc[(cohort,rate,deadline),"arm"]
                cache={}
                for arm in ARMS:
                    actual=policy if arm=="selected" else arm
                    if actual not in cache:
                        res=run_arm(trace,pool,orders,actual,deadline,seed,schedules)
                        states=res["state"][DROP:]
                        passed=states==1
                        full=trace["scores"][DROP:].sum(1)<pool["cut"]
                        assert not (passed & ~full).any() and not ((states==2) & full).any()
                        cache[actual]=(len(bad),int((~bad).sum()),int(bad.sum()),int(passed[~bad].sum()),
                                       int(passed[bad].sum()),int((states==0).sum()),int(res["bytes"][DROP:].sum()),
                                       float(res["time"][DROP:].sum()))
                    rows.append((cohort,rate,deadline,seed,scorer,arm,actual,*cache[actual]))
        return rows

    jobs=[(c,r,s) for c in COHORTS for r in RATES for s in TEST_SEEDS]
    with ThreadPoolExecutor(args.workers) as workers:
        data=pd.DataFrame([r for rows in workers.map(one,jobs) for r in rows],
                          columns=["cohort","rate","deadline","seed","scorer","arm","schedule",*COUNTERS])
    data.to_csv(OUT/"transfer_seeds.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    rng=np.random.default_rng(19093);nseeds=len(TEST_SEEDS)
    draws=rng.integers(0,nseeds,(4000,nseeds))
    records=[]
    for key,g in data.groupby(["cohort","rate","deadline","scorer"]):
        cohort,rate,d,scorer=key
        baseline=g[g.arm.eq("all")].sort_values("seed")[list(COUNTERS)].to_numpy()
        yref=reduce_counts(baseline.sum(0))
        yref_boot=reduce_counts(baseline[draws].sum(1))
        rule=rules.loc[cohort,rate,d]
        for arm in ARMS:
            sub=g[g.arm.eq(arm)].sort_values("seed")
            vals=sub[list(COUNTERS)].to_numpy()
            mean=reduce_counts(vals.sum(0))
            intervals=np.quantile(reduce_counts(vals[draws].sum(1))-yref_boot,[.025,.975],axis=0)
            record=dict(cohort=cohort,rate=rate,deadline=d,scorer=scorer,arm=arm,
                        schedule=sub.schedule.iloc[0],meets_frozen_limits=bool(mean[0]/100>=rule.minimum_yield and mean[1]/100<=rule.maximum_escape))
            for i,var in enumerate(("yield","escape","timeout","bytes","mean_ms","cost")):
                record[var]=mean[i];record[f"delta_{var}"]=mean[i]-yref[i]
                record[f"lo_{var}"],record[f"hi_{var}"]=intervals[:,i]
            records.append(record)
    pd.DataFrame(records).to_csv(OUT/"transfer_summary.csv",index=False)
    print(f"Checked {len(data)} seed records and {len(records)} policy/cohort/score/load/deadline cells.")
if __name__=="__main__":main()
