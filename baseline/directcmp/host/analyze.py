"""Paired analysis of stored TCP-loopback inspection trials. Run offline from any directory."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
IN = BASE/'inputs'
OUT = BASE/'results'
B = 10_000
DEADLINE_MS = 10

def load(case):
    filename = 'selected_policy_host.csv.gz' if case == 'selected' else 'fixed_two_view_host.csv.gz'
    raw = pd.read_csv(IN / filename)
    if case == 'selected':
        d = raw[raw.policy.isin(['eager','timer'])].copy()
        d['policy'] = d.policy.replace({'timer':'staged'})
        d['response_payload_B'] = d['bytes']
        # The host protocol exchanges a 5-byte request, 4-byte reply length and 16-byte score frame per requested camera.
        d['framed_app_B'] = d['bytes'] + 9*d.messages
        assert (d['bytes'] == 16*d.messages).all()
    else:
        d = raw[raw.arm.isin(['eager_scores','staged_scores'])].copy()
        d['policy'] = d.arm.replace({'eager_scores':'eager','staged_scores':'staged'})
        d['messages'] = d.requested
        d['framed_app_B'] = d.app_B
        d['response_payload_B'] = d.payload_B
        assert (d.threshold==12).all()
        d['effective_decision_ms'] = d.first_certificate_ms.fillna(DEADLINE_MS).clip(upper=DEADLINE_MS)
        d['timeout_pct'] = d.disposition.eq('timeout_hold')*100.
        assert (d.reference.eq(1) & d.first_certificate_ms.le(DEADLINE_MS)).equals(d.release.eq(1))
        assert d.first_certificate_ms.isna().sum() == 3
    assert (d.release <= d.reference).all()
    assert set(d.rep)=={0,1,2}
    key=['product','bad','idx','rep']
    assert d.groupby(key)['policy'].size().eq(2).all()
    assert d.groupby(['idx','rep']).reference.nunique().eq(1).all()
    assert (d.groupby('idx').size()==6).all()
    assert d.groupby('idx')[['product','bad','reference']].nunique().max().max()==1
    return d.sort_values(key),filename

def analysis(d):
    cols=['product','bad','idx','rep','reference']
    arms = [d[d.policy==name].set_index(cols).sort_index() for name in ('eager','staged')]
    a,b = arms
    assert a.index.equals(b.index)
    parts = a.reset_index().drop_duplicates(['product','bad','idx'])
    bad = parts.bad.to_numpy(dtype=bool)
    strat = parts.groupby(['product','bad'],sort=True).indices
    rng = np.random.default_rng(15492)
    # Sample an entire part (both arms and all three repeats) within its product/truth stratum.
    # Writing draws in stratum order preserves the class positions in the sorted array.
    plan = np.column_stack([rng.choice(ids,(B,len(ids)),replace=True) for ids in strat.values()])
    assert np.array_equal(np.concatenate(list(strat.values())),np.arange(len(parts)))

    def values(c):
        return np.stack([t[c].to_numpy().reshape(len(parts),3) for t in arms],axis=-1)
    exp=values('release'); full=values('reference') if 'reference' in a else np.repeat(parts.reference.to_numpy()[:,None,None],3,1).repeat(2,2)
    metrics=[
        ('response_payload_B','B/part','mean',values('response_payload_B'),None),
        ('framed_app_B','B/part','mean',values('framed_app_B'),None),
        ('reports','reports/part','mean',values('messages'),None),
        ('drain_p50_ms','ms','p50',values('drain_ms'),None),
        ('drain_p95_ms','ms','p95',values('drain_ms'),None),
        ('good_held_pct','percent','mean',100*(1-exp),~bad),
        ('defective_released_pct','percent','mean',100*exp,bad),
        ('complete_detector_good_held_pct','percent','mean',100*(1-full),~bad),
        ('good_fullpass_held_by_deadline_pct','percent','mean',100*(full-exp),~bad),
        ('complete_detector_defective_released_pct','percent','mean',100*full,bad),
        ('defective_fullpass_held_by_deadline_pct','percent','mean',100*(full-exp),bad),
    ]
    if 'effective_decision_ms' in a:
        metrics.extend([
            ('effective_decision_p50_ms','ms','p50',values('effective_decision_ms'),None),
            ('effective_decision_p95_ms','ms','p95',values('effective_decision_ms'),None),
            ('timeout_disposition_pct','percent','mean',values('timeout_pct'),None),
        ])
    rows=[]
    for name,unit,fn,v,mask in metrics:
        draws=plan if mask is None else plan[:,mask]
        chosen=v if mask is None else v[mask]
        def summarize(array,axes):
            if fn=='mean':
                return np.mean(array,axis=axes)
            return np.quantile(array,.5 if fn=='p50' else .95,axis=axes,method='linear')
        arm_est=summarize(chosen,(0,1))
        diffs=[]
        for i in range(0,B,100):
            est=summarize(v[draws[i:i+100]],(1,2))
            diffs.extend(est[:,1]-est[:,0])
        lo,hi = np.quantile(diffs,[.025,.975])
        rows.append(dict(metric=name,unit=unit,unique_parts=len(chosen),matched_presentations=chosen.shape[0]*3,all_five=arm_est[0],staged=arm_est[1],
                         difference_staged_minus_all=arm_est[1]-arm_est[0],paired_bootstrap_difference_lo95=lo,paired_bootstrap_difference_hi95=hi))
    return pd.DataFrame(rows)

def plot_host(d):
    color={'eager':'#4A5364','staged':'#087E80'}
    label={'eager':'All five at once','staged':'Product-specific stages'}
    fig,ax=plt.subplots(figsize=(6.8,2.8))
    for arm,g in d.groupby('policy'):
        t=np.sort(g.drain_ms.to_numpy()); y=100*np.arange(1,len(t)+1)/len(t)
        ax.step(np.r_[0,t],np.r_[0,y],where='post',label=label[arm],color=color[arm],lw=1.8,linestyle='-' if arm=='staged' else '--')
        for pct in [.5,.95]:
            x=np.quantile(t,pct)
            ax.plot(x,100*pct,'o',mec='white',mew=.7,ms=5,color=color[arm])
    ax.grid(axis='y',color='#e1e5e9',linewidth=.65)
    ax.spines[['top','right']].set_visible(False)
    ax.set(xlim=(0,15),ylim=(0,102),xlabel='Elapsed time until requested replies finished (ms)',ylabel='Trials finished (%)',yticks=[0,25,50,75,95])
    ax.legend(frameon=False,loc='lower right')
    fig.tight_layout()
    fig.savefig(OUT/'selected_host_drain.pdf',bbox_inches='tight')
    plt.close(fig)

def main():
    OUT.mkdir(exist_ok=True)
    schedules=pd.read_csv(IN/'manta_schedules.csv').query('split=="random"').set_index('product')
    assert schedules['cut'].eq(12).all()
    audit={'deadline_ms':DEADLINE_MS,'selected_policy_score_cutoff':12,'bootstrap_draws':B}
    tables=[]
    for case in ('selected','fixed_two'):
        d,filename=load(case)
        summary=analysis(d)
        summary.insert(0,'host_session',case)
        tables.append(summary)
        rates=d.groupby(['policy','bad'],sort=True).agg(presentations=('idx','size'),parts=('idx','nunique'),released=('release','sum'),full_detector_releasable=('reference','sum')).reset_index()
        rates.to_csv(OUT/(case+'_release_counts.csv'),index=False)
        axinfo=dict(source_sha256=hashlib.sha256((IN/filename).read_bytes()).hexdigest(),
                    comparisons_per_arm=int(len(d)/2),parts=int(d.idx.nunique()),products=int(d['product'].nunique()))
        audit[case]=axinfo
        if case=='selected':
            assert len(d)==1824 and d.idx.nunique()==304
            assert set(d['product'])==set(schedules.index)
            plot_host(d)
        else:
            assert len(d)==2400 and not schedules.loc[d['product'].unique(),'timer_mask'].isin([3]).any()
            axinfo['selected_policy_first_masks_on_these_products']=schedules.loc[d['product'].unique(),'timer_mask'].astype(int).to_dict()
            axinfo['fixed_two_policy_first_mask']=3
            axinfo['absent_certificates']=d.groupby('policy').first_certificate_ms.apply(lambda x:int(x.isna().sum())).to_dict()
    pd.concat(tables,ignore_index=True).to_csv(OUT/'host_policy_comparison.csv',index=False,float_format='%.8f')
    (OUT/'verification.json').write_text(json.dumps(audit,indent=2)+'\n')

if __name__=='__main__':
    main()
