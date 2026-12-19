"""Audit error and wire totals against the separately simulated per-part states."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

def check(metrics_dir, raw_dir):
    summary=pd.read_csv(metrics_dir/'operational_confusion.csv')
    checked=0;events=0
    for r in summary.itertuples():
        with np.load(raw_dir/f'{r.cohort}_{r.rate_parts_s}_{r.deadline_ms}.npz') as d:
            arm='eager' if r.policy=='all_five' else 'staged'
            state=d[arm+'_state']
            t=d[arm+'_command_ms']
            bad=d['defect'].astype(bool);full=d['full_pass'].astype(bool)
            release=(state==1); hold=(state==2); unresolved=(state==0)
            missing=~release
            assert np.all(release|hold|unresolved)
            assert np.all((t>=0)&(t<=r.deadline_ms+1e-8)) and (t[unresolved]==r.deadline_ms).all()
            assert (full[release]).all() and (~full[hold]).all()
            assert int(np.sum(~bad&release))==r.true_negative_good_released
            assert int(np.sum(~bad&missing))==r.false_positive_good_held
            assert int(np.sum(bad&missing))==r.true_positive_defective_held
            assert int(np.sum(bad&release))==r.false_negative_defective_released
            assert int(np.sum(~bad&~full))==r.full_evidence_false_positive_good_held
            assert int(np.sum(~bad&full&unresolved))==r.additional_good_holds_on_full_detector_pass
            assert int(np.sum(bad&full))==r.full_evidence_false_negative_defective_released
            assert int(np.sum(bad&full&unresolved))==r.full_detector_defective_passes_prevented_by_missing_evidence
            assert int(np.sum(d[arm+'_wire_bytes']))==r.serialized_bytes
            checked+=1;events+=bad.size
    receipt={'policy_cell_matches':checked,'instrumented_policy_presentations':events,
             'counts_per_policy_cell':9,'status':'matched'}
    print(json.dumps(receipt,indent=2))
    (metrics_dir/'instrumented_validation.json').write_text(json.dumps(receipt,indent=2)+'\n')

if __name__=='__main__':
    base=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metrics',type=Path,default=base/'results')
    p.add_argument('--raw',type=Path,default=base.parent/'replay'/'results'/'raw')
    args=p.parse_args();check(args.metrics,args.raw)
