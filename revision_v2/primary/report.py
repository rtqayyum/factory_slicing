"""Pooled class-specific outcomes and simultaneous, paired seed-bootstrap contrasts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from study import *

OUT=HERE/'results'
COUNTS=['n','good','bad','gr','br','to','nbytes','high']
KEY=['cohort','rate','deadline']
NAMES={'all':'All five','fixed':'Product-specific staging','greedy':'Greedy group','always_poll':'Unconditional two-wave','random':'Random group','single':'Best single view first'}
def boot_cost(arr):
    n,g,b,gr,br,t,byte,_=[arr[:,j] for j in range(len(COUNTS))]
    return 1-gr/g+5*br/b+.1*(byte/n)/265+.25*t/n

def intervals(test,choices):
    weights=np.random.default_rng(97133).multinomial(len(TEST_SEEDS),np.ones(len(TEST_SEEDS))/len(TEST_SEEDS),size=10000)
    contrasts=[]; pairs=[]; keys=[]
    indexed=test.set_index(KEY).sort_index()
    for c in choices[choices.scenario=='reference'].itertuples():
        key=(c.cohort,c.rate,c.deadline)
        sub=indexed.loc[key]
        def byseed(arm):return sub[sub.arm.eq(arm)].set_index('seed').sort_index()[COUNTS].to_numpy()
        p=byseed(c.arm)
        for label,ref in (('all','all'),('static',c.static_arm)):
            refdata=byseed(ref)
            est=boot_cost(refdata.sum(axis=0,keepdims=True))[0]-boot_cost(p.sum(axis=0,keepdims=True))[0]
            boot=boot_cost(weights@refdata)-boot_cost(weights@p)
            keys.append((*key,label));contrasts.append(est);pairs.append(boot)
    B=np.stack(pairs,axis=1);point=np.array(contrasts);se=B.std(axis=0,ddof=1)
    norm=np.divide(B-point[None,:],se[None,:],out=np.zeros_like(B),where=se[None,:]>1e-14)
    crit=np.quantile(np.max(np.abs(norm),axis=1),.95)
    out=pd.DataFrame(keys,columns=KEY+['comparison'])
    out['benefit']=point;out['low']=point-crit*se;out['high']=point+crit*se
    out['pointwise_low']=np.quantile(B,.025,axis=0);out['pointwise_high']=np.quantile(B,.975,axis=0)
    out.to_csv(OUT/'cost_intervals.csv',index=False)
    return out,crit

def plot_main(s,delta):
    keys=[(c,r) for c in COHORTS for r in RATES]
    fig,axs=plt.subplots(1,3,figsize=(8.3,3.0),gridspec_kw={'width_ratios':[1,1,.92]})
    for j,(name,title) in enumerate((('all','A   Gain over all five'),('static','B   Gain over selected static'))):
        a=axs[j];printdf=delta.query('comparison==@name').set_index(KEY)
        grid=np.array([[100*printdf.loc[(*k,d),'benefit'] for d in DEADLINES] for k in keys])
        a.imshow(grid,vmin=-1,vmax=15,cmap='Blues',aspect='auto')
        for i,k in enumerate(keys):
            for h,d in enumerate(DEADLINES):
                t=grid[i,h]
                a.text(h,i,(f'{t:.1f}' if abs(t)>.049 else '0'),ha='center',va='center',fontsize=8,color='white' if t>9 else '#102338')
        a.set_title(title,loc='left',fontsize=9,weight='bold',pad=6)
    ax=axs[-1];status=s.set_index(KEY)
    cats=[];labels=[]
    for k in keys:
        vals=[];texts=[]
        for d in DEADLINES:
            row=status.loc[(*k,d)]
            if not row.qualified:c,t=0,'Fallback'
            elif row.test_yield_ok and row.test_escape_ok:c,t=1,'Both'
            elif not row.test_escape_ok and row.test_yield_ok:c,t=2,'Escape'
            elif not row.test_yield_ok and row.test_escape_ok:c,t=3,'Yield'
            else:c,t=3,'Neither'
            vals.append(c);texts.append(t)
        cats.append(vals);labels.append(texts)
    ax.imshow(cats,cmap=ListedColormap(['#e4e7e9','#baddcd','#f5c8a3','#eab6cc']),vmin=0,vmax=3,aspect='auto')
    for i,row in enumerate(labels):
        for h,t in enumerate(row): ax.text(h,i,t,ha='center',va='center',fontsize=6.8,color='#22272b')
    ax.set_title('C   Frozen limits on test',loc='left',fontsize=9,weight='bold',pad=6)
    for j,a in enumerate(axs):
        a.set_xticks(range(4),labels=DEADLINES,fontsize=8)
        a.set_yticks(range(6),labels=['MANTA    250','900','1,100','Real-IAD    250','900','1,100'] if j==0 else [])
        a.tick_params(axis='y',labelsize=8,length=0);a.tick_params(axis='x',length=0)
        a.axhline(2.5,color='white',linewidth=2.2)
        for x in [.5,1.5,2.5]:a.axvline(x,color='white',linewidth=.7)
        for y in [.5,1.5,3.5,4.5]:a.axhline(y,color='white',linewidth=.7)
        for sp in a.spines.values():sp.set_visible(False)
        a.set_xlabel('Deadline (ms)',fontsize=8)
    fig.subplots_adjust(left=.14,right=.996,top=.89,bottom=.18,wspace=.12)
    fig.savefig(OUT/'adaptive_conditions.pdf',bbox_inches='tight',pad_inches=.015);plt.close(fig)

def analyze(dev,test,choices):
    cell=summarize_counts(test.groupby(KEY+['arm'])[COUNTS].sum()).reset_index()
    median=test.groupby(KEY+['arm']).median_ms.mean().rename('mean_seed_median_ms').reset_index()
    cell=cell.merge(median,on=KEY+['arm']);cell['J']=cost(cell,REFERENCE)
    cell.to_csv(OUT/'all_arms_heldout.csv',index=False)
    scoped=choices.merge(cell,on=KEY+['arm'])
    scoped['test_yield_ok']=scoped['yield']>=scoped.minimum_yield
    scoped['test_escape_ok']=scoped.escape<=scoped.maximum_escape
    scoped['tested_meets_both']=scoped.test_yield_ok & scoped.test_escape_ok
    scoped['switch_fraction']=scoped.high/scoped.n
    scoped['cost']=scoped.apply(lambda r:cost(r,SCENARIOS[r.scenario]),axis=1)
    scoped.to_csv(OUT/'heldout_selections.csv',index=False)
    s=scoped[scoped.scenario.eq('reference')]
    delta,crit=intervals(test,choices)
    plot_main(s,delta)
    summary={}
    for scen,g in scoped.groupby('scenario'):
        base=s[KEY+['arm']].rename(columns={'arm':'refarm'})
        aligned=g.merge(base,on=KEY)
        summary[scen]={'admitted':int(g.qualified.sum()),'changed_vs_reference':int((aligned.refarm!=aligned.arm).sum()),
                       'dynamic':int(g.arm.isin(ADAPT).sum()),'admitted_and_test_pass':int((g.qualified&g.tested_meets_both).sum())}
    out={'scenarios':summary,'simultaneous_critical':crit,
         'main_family_counts':{name:{'positive':int((dd.low>1e-12).sum()),'negative':int((dd.high< -1e-12).sum()),'equal':int((dd.benefit==0).sum())}
                               for name,dd in delta.groupby('comparison')}}
    (OUT/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
