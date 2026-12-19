"""Repeat archived choices on formerly unused traffic draws and the same test image pool."""
from pathlib import Path
import sys
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'research'),str(HERE.parent/'primary')]
from engine import make_trace,load_pool
from study import fit_orders,run_arm,metrics,prepare,summarize_counts,cost,REFERENCE

def main():
    pan=pd.read_csv(HERE.parent/'primary/results/selected_rules.csv').query("scenario=='reference'")
    rows=[]
    for cohort,sub in pan.groupby('cohort'):
        pool=load_pool(cohort,'test','boost')
        order=fit_orders(load_pool(cohort,'fit','boost'))
        for rule in sub.itertuples(index=False):
            for seed in range(6000,6020):
                trace=make_trace(pool,seed,rule.rate)
                blocks=prepare(trace,pool,order,seed)
                for arm in sorted({'all',rule.arm}):
                    out=run_arm(trace,pool,order,arm,rule.deadline,seed,blocks)
                    rows.append(dict(cohort=cohort,rate=rule.rate,deadline=rule.deadline,seed=seed,arm=arm,**metrics(trace,out)))
    out=HERE/'results';out.mkdir(exist_ok=True)
    df=pd.DataFrame(rows)
    df.to_csv(out/'confirmation_seeds.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    keys=['cohort','rate','deadline','arm']
    g=summarize_counts(df.groupby(keys)[['n','good','bad','gr','br','to','nbytes']].sum()).reset_index()
    g['J']=cost(g,REFERENCE)
    selected=pan.merge(g,on=keys,validate='1:1')
    selected['pass_both']=(selected['yield']>=selected.minimum_yield)&(selected.escape<=selected.maximum_escape)
    selected.to_csv(out/'confirmation_cells.csv',index=False)
    print(pd.crosstab(selected.qualified,selected.pass_both))
    print(selected.query("cohort=='Real-IAD' and rate==1100")[['deadline','arm','yield','escape','maximum_escape','J']].to_string(index=False))
if __name__=='__main__':main()
