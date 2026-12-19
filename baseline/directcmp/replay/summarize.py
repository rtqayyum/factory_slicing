"""Quantify command latency, matched good-release latency and class-conditional errors."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
KEY=['cohort','rate_parts_s','deadline_ms']
BOOT_SEEDS=np.random.default_rng(87231).integers(0,20,size=(10000,20))


def ms(values):
    if not len(values):
        return np.nan,np.nan,np.nan,np.nan
    q=np.percentile(values,[50,95,99])
    return (float(np.mean(values)),*map(float,q))


def pct(mask,denominator):
    return 100*np.count_nonzero(mask)/np.count_nonzero(denominator)


def summarize_arm(z,arm,good,bad,full,both):
    state=z[f'{arm}_state']
    time=z[f'{arm}_command_ms']
    released=state==1
    certain_hold=state==2
    expired=state==0
    wire=z[f'{arm}_wire_bytes']
    n=good.size
    r={'policy':arm,'presentations':n,'good_presentations':good.sum(),'defective_presentations':bad.sum(),
       'timely_good_releases':(released&good).sum(),'defective_releases':(released&bad).sum(),
       'evidence_held_good':(certain_hold&good).sum(),'timeout_held_good':(expired&good).sum(),
       'evidence_held_defective':(certain_hold&bad).sum(),'timeout_held_defective':(expired&bad).sum(),
       'wire_bytes_per_part':wire.mean(),
       'timeout_pct':100*expired.mean(),'evidence_hold_pct':100*certain_hold.mean(),'release_pct':100*released.mean(),
       'good_hold_pct':pct(good & ~released,good),'defect_release_pct':pct(bad & released,bad),
       'good_release_pct':pct(good & released,good),'defect_hold_pct':pct(bad & ~released,bad),
       'good_evidence_hold_pct':pct(good & certain_hold,good),'good_timeout_hold_pct':pct(good & expired,good),
       'defect_evidence_hold_pct':pct(bad & certain_hold,bad),'defect_timeout_hold_pct':pct(bad & expired,bad),
       'full_detector_false_positive_pct':pct(good&~full,good),'full_detector_false_negative_pct':pct(bad&full,bad),
       'additional_good_hold_pct':pct(good & full & ~released,good),
       'prevented_defect_release_pct':pct(bad & full & ~released,bad),
       'common_good_releases':both.sum()}
    assert abs(r['good_hold_pct']-r['full_detector_false_positive_pct']-r['additional_good_hold_pct'])<1e-10
    assert abs(r['defect_release_pct']-r['full_detector_false_negative_pct']+r['prevented_defect_release_pct'])<1e-10
    for suffix,subset in [('command',time.ravel()),('all_good_command',time[good]),('all_defective_command',time[bad]),
                          ('certified',time[~expired]),('good_release',time[good&released]),('common_good_release',time[both])]:
        for name,num in zip(('mean','median','p95','p99'),ms(subset)):
            r[f'{name}_{suffix}_ms']=num
    return r


def summarize(data_dir):
    rows=[]
    pairs=[]
    blocks=[]
    for path in sorted((data_dir/'raw').glob('*.npz')):
        cohort,rate,deadline=path.stem.split('_')
        cell=dict(zip(KEY,[cohort,int(rate),int(deadline)]))
        with np.load(path) as file:
            z=dict(file)
        bad=z['defect'].astype(bool)
        good=~bad
        full=z['full_pass'].astype(bool)
        er=z['eager_state']==1
        sr=z['staged_state']==1
        both=good&er&sr
        records={}
        for arm in ('eager','staged'):
            records[arm]=summarize_arm(z,arm,good,bad,full,both)
            rows.append({**cell,**records[arm]})
        differences=z['staged_command_ms']-z['eager_command_ms']
        pair={**cell,'common_good_releases':both.sum(),'staged_only_good_releases':(good&~er&sr).sum(),
              'eager_only_good_releases':(good&er&~sr).sum(),
              'common_defective_releases':(bad&er&sr).sum(),'staged_only_defective_releases':(bad&~er&sr).sum(),
              'eager_only_defective_releases':(bad&er&~sr).sum()}
        for metric in ['mean_command_ms','median_command_ms','p95_command_ms','mean_common_good_release_ms',
                       'median_common_good_release_ms','p95_common_good_release_ms','mean_good_release_ms',
                       'good_hold_pct','defect_release_pct','timeout_pct','wire_bytes_per_part']:
            pair[f'delta_{metric}']=records['staged'][metric]-records['eager'][metric]
        for label,vals in [('paired_command_diff',differences.ravel()),('paired_common_good_diff',differences[both])]:
            for name,num in zip(('mean','median','p95','p99'),ms(vals)):
                pair[f'{name}_{label}_ms']=num
        pair['wire_bytes_saved_pct']=100*(1-records['staged']['wire_bytes_per_part']/records['eager']['wire_bytes_per_part'])
        for i in range(differences.shape[0]):
            blocks.append({**cell,'seed':i,'n':len(differences[i]),'good':good[i].sum(),'defective':bad[i].sum(),
                 'good_common_releases':both[i].sum(),'common_good_delta_ms_sum':differences[i][both[i]].sum(),
                 'all_delta_ms_sum':differences[i].sum(),
                 'good_holds_delta':(good[i]&~sr[i]).sum()-(good[i]&~er[i]).sum(),
                 'defective_passes_delta':(bad[i]&sr[i]).sum()-(bad[i]&er[i]).sum(),
                 'timeouts_delta':(z['staged_state'][i]==0).sum()-(z['eager_state'][i]==0).sum()})
        pairs.append(pair)
    summary=pd.DataFrame(rows).sort_values(KEY+['policy'])
    paired=pd.DataFrame(pairs).set_index(KEY).sort_index()
    seed=pd.DataFrame(blocks).sort_values(KEY+['seed'])
    # Paired whole-seed resampling. Percentile intervals below are pointwise and
    # condition on these test pools, detector schedules and simulated traffic.
    for key,group in seed.groupby(KEY):
        for name,sum_col,n_col,scale in [('mean_command_ms','all_delta_ms_sum','n',1),
               ('mean_common_good_release_ms','common_good_delta_ms_sum','good_common_releases',1),
               ('good_hold_pct','good_holds_delta','good',100),('defect_release_pct','defective_passes_delta','defective',100),
               ('timeout_pct','timeouts_delta','n',100)]:
            samples=group[sum_col].to_numpy()[BOOT_SEEDS].sum(axis=1)
            denom=group[n_col].to_numpy()[BOOT_SEEDS].sum(axis=1)
            values=scale*samples[denom!=0]/denom[denom!=0]
            lo,hi=np.percentile(values,[2.5,97.5]) if len(values) else [np.nan,np.nan]
            paired.loc[key,[f'delta_{name}_pt95_lo',f'delta_{name}_pt95_hi']]=[lo,hi]
    assert len(summary)==48 and len(paired)==24 and len(seed)==480
    summary.to_csv(data_dir/'summary.csv',index=False,float_format='%.10g')
    paired.reset_index().to_csv(data_dir/'paired.csv',index=False,float_format='%.10g')
    seed.to_csv(data_dir/'paired_seed.csv',index=False,float_format='%.12g')
    return summary,paired


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=HERE/'results')
    args=ap.parse_args()
    s,p=summarize(args.output)
    print(s.query('rate_parts_s==1100')[['cohort','deadline_ms','policy','mean_command_ms','median_command_ms','p95_command_ms','mean_common_good_release_ms','timeout_pct','good_hold_pct','defect_release_pct']].round(3).to_string(index=False))
