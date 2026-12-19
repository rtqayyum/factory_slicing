"""Pooled first-action times for the two state-dependent policies chosen at reference weights."""
import numpy as np
import pandas as pd
from study import HERE,TEST_SEEDS,N,DROP,ADAPT,run_arm,fit_orders
from engine import load_pool,make_trace

def main():
    path=HERE/'results'
    rows=pd.read_csv(path/'selected_rules.csv').query("scenario=='reference'")
    records=[]
    for row in rows[rows.arm.isin(ADAPT)].itertuples():
        pool=load_pool(row.cohort,'test')
        order=fit_orders(load_pool(row.cohort,'fit'))
        for arm in dict.fromkeys(['all','fixed',row.static_arm,row.arm]):
            times=[]
            for seed in TEST_SEEDS:
                trace=make_trace(pool,seed,row.rate,N)
                out=run_arm(trace,pool,order,arm,row.deadline,seed)
                times.append(out['time'][DROP:])
            t=np.concatenate(times)
            records.append(dict(cohort=row.cohort,rate=row.rate,deadline=row.deadline,
                                arm=arm,n=len(t),median=np.median(t),p95=np.quantile(t,.95)))
    pd.DataFrame(records).to_csv(path/'switch_times.csv',index=False)
if __name__=='__main__':main()
