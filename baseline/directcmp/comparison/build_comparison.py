"""Combine verified arm counts, observed event times and paired inferences in one case per row."""
from pathlib import Path
import numpy as np
import pandas as pd
base=Path(__file__).resolve().parent
root=base.parent
keys=['cohort','rate_parts_s','deadline_ms']
metrics=pd.read_csv(root/'metrics/results/operational_confusion.csv')
errors=pd.read_csv(root/'metrics/results/paired_error_and_wire_effects.csv')
replay=pd.read_csv(root/'replay/results/summary.csv')
effects=pd.read_csv(root/'replay/results/paired.csv')
timing=pd.read_csv(root/'latencyfig/results/matched_good_latency.csv')
replay['policy']=replay.policy.replace({'eager':'all_five'})
arm=metrics.merge(replay,on=keys+['policy'],suffixes=('','_replay'),validate='one_to_one')
for v,w in [('false_hold_pct','good_hold_pct'),('defect_pass_pct','defect_release_pct'),('bytes_per_part','wire_bytes_per_part')]:
    np.testing.assert_allclose(arm[v],arm[w],atol=1e-6)
columns=['cutoff','paired_seeds','good_presentations','defective_presentations']
fields=['median_command_ms','p95_command_ms','mean_command_ms','timeout_pct','bytes_per_part','good_release_pct','false_hold_pct','defect_pass_pct','hold_precision_pct','hold_recall_pct','hold_F1_pct','balanced_accuracy_pct','false_positive_good_held','false_negative_defective_released','true_positive_defective_held','true_negative_good_released','additional_good_holds_on_full_detector_pass','evidence_held_good','timeout_held_good','evidence_held_defective','timeout_held_defective']
out=arm[keys+columns].drop_duplicates().set_index(keys)
for name,group in arm.groupby('policy'):
    key=name
    out=out.join(group.set_index(keys)[fields].add_prefix(key+'_'),validate='one_to_one')
ecols=[c for c in errors if c.startswith(('bytes_saved_pct','false_hold_change_pp','defect_pass_change_pp')) and '_pointwise_' not in c]
out=out.join(errors.set_index(keys)[ecols],validate='one_to_one')
pcols=['delta_median_command_ms','delta_p95_command_ms','delta_mean_command_ms','delta_mean_command_ms_pt95_lo','delta_mean_command_ms_pt95_hi','delta_timeout_pct']
out=out.join(effects.set_index(keys)[pcols],validate='one_to_one')
cols=['common_good_releases','all_five_only_good','staged_only_good','eager_common_good_p50_ms','staged_common_good_p50_ms','median_paired_common_good_diff_ms','staged_faster_among_common_pct']
out=out.join(timing.set_index(keys)[cols],validate='one_to_one')
quant=pd.read_csv(root/'latencyfig/results/latency_quantile_intervals.csv').set_index(keys)
qfields=[c for c in quant.columns if 'pointwise_boot' in c and not c.startswith('mean_seed')]
out=out.join(quant[qfields],validate='one_to_one')
out=out.reset_index().replace({'MANTA':'MANTA-Tiny'})
assert len(out)==24 and (out.bytes_saved_pct>0).all()
assert (out.all_five_false_positive_good_held+out.all_five_true_negative_good_released==out.good_presentations).all()
assert (out.staged_false_negative_defective_released+out.staged_true_positive_defective_held==out.defective_presentations).all()
size=out.query('rate_parts_s==1100 and deadline_ms==20 and cohort=="Real-IAD"').iloc[0]
assert size.all_five_false_positive_good_held-size.staged_false_positive_good_held==3673 and size.staged_false_negative_defective_released-size.all_five_false_negative_defective_released==210
(base/'data').mkdir(parents=True,exist_ok=True)
out.to_csv(base/'data'/'Comparison.csv',index=False,float_format='%.8g')
print('Verified',len(out),'paired comparisons')
