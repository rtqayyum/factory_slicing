"""Compare whole-system hold/pass decisions on good and defective replay arrivals."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HOME = Path(__file__).resolve().parent
INPUT = HOME / 'inputs'
OUT = HOME / 'results'
CELL = ['cohort', 'rate_parts_s', 'deadline_ms']
POLICIES = {'eager': 'all_five', 'staged_queued_32B': 'staged'}
ENDPOINTS = ('false_hold_change_pp', 'defect_pass_change_pp', 'bytes_saved_pct')

def summarize_arm(g):
    n_good = int(g.intact.sum())
    n_bad = int(g.defective.sum())
    good_released = int(g.intact_released.sum())
    bad_released = int(g.defective_released.sum())
    full_good_released = int(g.full_intact_releasable.sum())
    full_bad_released = int(g.full_defective_releasable.sum())
    all_bytes = int((53*g.reports_sent + g.poll_bytes*g.polls_admitted).sum())
    false_holds = n_good - good_released
    res = dict(
        paired_seeds=len(g), good_presentations=n_good, defective_presentations=n_bad,
        true_negative_good_released=good_released, false_positive_good_held=false_holds,
        true_positive_defective_held=n_bad-bad_released, false_negative_defective_released=bad_released,
        full_evidence_false_positive_good_held=n_good-full_good_released,
        additional_good_holds_on_full_detector_pass=full_good_released-good_released,
        full_evidence_false_negative_defective_released=full_bad_released,
        full_detector_defective_passes_prevented_by_missing_evidence=full_bad_released-bad_released,
        serialized_bytes=all_bytes, bytes_per_part=all_bytes/(n_good+n_bad))
    assert false_holds==res['full_evidence_false_positive_good_held']+res['additional_good_holds_on_full_detector_pass']
    assert bad_released==res['full_evidence_false_negative_defective_released']-res['full_detector_defective_passes_prevented_by_missing_evidence']
    for k, num, den in [
        ('false_hold_pct',false_holds,n_good),
        ('defect_pass_pct', bad_released,n_bad),
        ('good_release_pct',good_released,n_good),
        ('hold_precision_pct',n_bad-bad_released,n_bad-bad_released+false_holds),
        ('hold_recall_pct',n_bad-bad_released,n_bad),
        ('hold_F1_pct',2*(n_bad-bad_released),2*(n_bad-bad_released)+false_holds+bad_released),
        ('defect_hold_pct',n_bad-bad_released,n_bad),
        ('full_evidence_false_hold_pct',n_good-full_good_released,n_good),
        ('additional_good_hold_pct',full_good_released-good_released,n_good),
        ('full_evidence_defect_pass_pct',full_bad_released,n_bad),
        ('prevented_defect_pass_pct',full_bad_released-bad_released,n_bad)]:
        res[k]=100*num/den
    res['balanced_accuracy_pct']=(res['good_release_pct']+res['defect_hold_pct'])/2
    return res

def bootstrap_inputs(e, s):
    for k in ('intact','defective','full_intact_releasable','full_defective_releasable'):
        np.testing.assert_array_equal(e[k],s[k])
    n_good=e.intact.to_numpy(); n_bad=e.defective.to_numpy()
    saved=s.intact_released.to_numpy()-e.intact_released.to_numpy()
    escaped=s.defective_released.to_numpy()-e.defective_released.to_numpy()
    ebytes=(53*e.reports_sent).to_numpy()
    sbytes=(53*s.reports_sent+32*s.polls_admitted).to_numpy()
    return np.stack((-saved, escaped, ebytes-sbytes),axis=1), np.stack((n_good,n_bad,ebytes),axis=1)

def main():
    OUT.mkdir(exist_ok=True)
    raw=pd.read_csv(INPUT/'paired_seed_counts.csv.gz')
    assert set(raw.policy)==set(POLICIES) and len(raw)==24*2*20
    assert (raw.intact_released<=raw.full_intact_releasable).all()
    assert (raw.defective_released<=raw.full_defective_releasable).all()
    totals=[];paired=[];num=[];den=[]
    for key,g in raw.groupby(CELL,sort=True):
        header=dict(zip(CELL,key),cutoff=int(g.cutoff.iloc[0]))
        arms={}
        for original,target in POLICIES.items():
            arm=g[g.policy==original].sort_values('seed')
            np.testing.assert_array_equal(arm.seed,np.arange(20))
            arms[target]=arm
            totals.append(dict(**header,policy=target,**summarize_arm(arm)))
        top,bot=bootstrap_inputs(arms['all_five'],arms['staged'])
        num.append(top);den.append(bot);paired.append(header)
    arm_metrics=pd.DataFrame(totals)
    arm_metrics.to_csv(OUT/'operational_confusion.csv', index=False,float_format='%.9g')
    num=np.hstack(num);den=np.hstack(den)
    # Shared bootstrap weights preserve the pairing of both schedules within each seed,
    # and re-use the same seed multiplicities for every condition and endpoint.
    rng=np.random.default_rng(20261218)
    draws=rng.integers(0,20,size=(10000,20))
    W=np.stack([np.bincount(idx,minlength=20) for idx in draws])
    est=100*num.sum(axis=0)/den.sum(axis=0)
    boot=100*(W@num)/(W@den)
    se=boot.std(axis=0,ddof=1);vary=se>1e-12
    crit=np.quantile((np.abs(boot[:,vary]-est[vary])/se[vary]).max(axis=1),.95)
    for i,rec in enumerate(paired):
        for j,k in enumerate(ENDPOINTS):
            idx=3*i+j;est_k=est[idx];se_k=se[idx] if vary[idx] else 0.
            rec[k]=est_k
            rec[k+'_simul_low95']=est_k-crit*se_k
            rec[k+'_simul_high95']=est_k+crit*se_k
            rec[k+'_pointwise_low95'],rec[k+'_pointwise_high95']=np.quantile(boot[:,idx],[.025,.975])
    effects=pd.DataFrame(paired)
    effects.to_csv(OUT/'paired_error_and_wire_effects.csv',index=False,float_format='%.9g')
    test=[]
    for c in ['MANTA','Real-IAD']:
        with np.load(INPUT/(c+'_test.npz')) as f:
            q=f['scores'];cut=int(f['cutoff']);bad=f['bad'].astype(bool)
        assert len(bad)==len(q) and q.shape[1]==5
        complete=q.sum(axis=1)<cut
        tp=(bad&~complete).sum();tn=(~bad&complete).sum()
        fp=(~bad&~complete).sum();fn=(bad&complete).sum()
        test.append(dict(cohort=c,cutoff=cut,distinct_good=int((~bad).sum()),distinct_defective=int(bad.sum()),
                         true_negative_good_released=tn,false_positive_good_held=fp,
                         true_positive_defective_held=tp,false_negative_defective_released=fn,
                         full_evidence_false_hold_pct=100*fp/(fp+tn),full_evidence_defect_pass_pct=100*fn/(fn+tp),
                         hold_precision_pct=100*tp/(tp+fp),hold_recall_pct=100*tp/(tp+fn),
                         hold_F1_pct=100*2*tp/(2*tp+fp+fn),balanced_accuracy_pct=50*(tp/(tp+fn)+tn/(tn+fp))))
    pd.DataFrame(test).to_csv(OUT/'full_detector_distinct_parts.csv',index=False,float_format='%.9g')
    receipt={'paired_cells':len(effects),'operational_rows':len(arm_metrics),'primary_endpoints':list(ENDPOINTS),
             'simultaneous_cell_endpoint_family':num.shape[1],'nonconstant_cell_endpoints':int(vary.sum()),
             'paired_seed_count':20,'bootstrap_replicates':len(W),'bootstrap_seed':20261218,'critical_value':float(crit)}
    (OUT/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    plot(arm_metrics)

def plot(frame):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    colors={'all_five':'#27546E','staged':'#AF472B'}
    titles=['Good parts held (%)','Defective parts released (%)','Bytes transmitted per part']
    cols=['false_hold_pct','defect_pass_pct','bytes_per_part']
    names={'all_five':'All five','staged':'Staged'}
    fig,axs=plt.subplots(2,3,figsize=(7.75,3.85),sharex=True,sharey='col')
    for row,(c,name) in enumerate([('MANTA','MANTA-Tiny'),('Real-IAD','Real-IAD')]):
        for col,(k,title) in enumerate(zip(cols,titles)):
            ax=axs[row,col]; g=frame[(frame.cohort==c)&(frame.rate_parts_s==1100)]
            for p in ('all_five','staged'):
                d=g[g.policy==p].sort_values('deadline_ms')
                ax.plot(d.deadline_ms,d[k],color=colors[p],marker='o' if p=='all_five' else 's',linestyle='-' if p=='all_five' else '--',label=names[p],linewidth=1.7,markersize=3.8)
            ax.set_xticks([5,10,15,20]);ax.grid(axis='y',alpha=.19,linewidth=.7)
            ax.tick_params(length=2.5,color='#5D6C73',labelsize=8)
            if col==0: ax.set_ylabel(name,fontweight='bold')
            if col==0: ax.set_ylim(-3,105);ax.set_yticks([0,25,50,75,100])
            if col==1: ax.set_ylim(-.12,4.0);ax.set_yticks([0,1,2,3,4])
            if col==2: ax.set_ylim(100,240);ax.set_yticks([100,140,180,220])
            if row==0: ax.set_title(title,fontsize=9.2,fontweight='bold')
            if row==1: ax.set_xlabel('Deadline (ms)')
            for spine in ['left','bottom']: ax.spines[spine].set_color('#96A6AC')
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,fontsize=9)
    fig.tight_layout(rect=(0,.065,1,1),pad=.8,w_pad=1.9,h_pad=.7)
    fig.savefig(OUT/'errors_and_traffic.pdf',bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(OUT/'errors_and_traffic.png',dpi=165,bbox_inches='tight')
    plt.close(fig)
if __name__=='__main__':
    main()
