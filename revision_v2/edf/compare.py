"""Join the frozen policy to the nonpreemptive all-five EDF benchmark by traffic seed."""
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
cols=['good','bad','gr','br','to','nbytes','n']
def rates(counts):
    good,bad,gr,br,timeouts,nb,n=counts.T
    y=gr/good; e=br/bad; b=nb/n; q=timeouts/n
    return np.stack([y,e,b,q,1-y+5*e+.1*b/265+.25*q],axis=-1)
def main():
    primary=HERE.parent/'primary'/'results'
    rules=pd.read_csv(primary/'selected_rules.csv').query("scenario=='reference'")
    test=pd.read_csv(primary/'test_seeds.csv.gz')
    edf=pd.read_csv(HERE/'results/edf_seeds.csv').query("order=='EDF'").rename(columns={
        'defective':'bad','good_released':'gr','defective_released':'br','timeouts':'to','bytes':'nbytes'})
    ids=['cohort','rate','deadline']
    res=[]
    for idx,pick in enumerate(rules.itertuples(index=False)):
        key={k:getattr(pick,k) for k in ids}
        sub=lambda g:g.loc[np.logical_and.reduce([g[k].eq(v) for k,v in key.items()])].sort_values('seed')
        new=sub(test[test.arm.eq(pick.arm)]);ref=sub(edf)
        assert np.array_equal(new[['seed','good','bad']].values,ref[['seed','good','bad']].values)
        a=new[cols].to_numpy(); b=ref[cols].to_numpy()
        change=rates(a.sum(0))-rates(b.sum(0))
        draws=np.random.default_rng(7191+idx).integers(0,len(a),(5000,len(a)))
        sampled=rates(a[draws].sum(1))-rates(b[draws].sum(1))
        lo,hi=np.quantile(sampled,[.025,.975],axis=0)
        for j,q in enumerate(['yield','escape','bytes','timeout','cost']):
            res.append(dict(**key,rule=pick.arm,development_qualified=pick.qualified,metric=q,delta=change[j],
                            lower=lo[j],upper=hi[j],selected=rates(a.sum(0))[j],edf=rates(b.sum(0))[j]))
    df=pd.DataFrame(res)
    df.to_csv(HERE/'results/selected_vs_edf.csv',index=False)
    print(df.query("rate==1100 and deadline==20").to_string(index=False))
if __name__=='__main__':main()
