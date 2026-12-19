"""Confidence intervals for paired pooled latency quantile contrasts over replay seeds."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def bootstrap_quantiles(groups, weights, probabilities):
    # Each row in weights resamples whole seeds. Evaluate the exact order statistics
    # of that reweighted pool, without sorting a 60,000-record replicate repeatedly.
    groups = [np.sort(values) for values in groups]
    lengths = np.array([len(x) for x in groups])
    n = weights @ lengths
    if n.max() == 0:
        return np.full((len(probabilities),len(weights)), np.nan)
    if n.min() == 0:
        raise ValueError('Resample with empty common subgroup; adapt the confidence interval before using it')
    support = np.unique(np.concatenate(groups))
    ranks = np.stack([np.searchsorted(g, support, 'right') for g in groups], axis=1)
    values = []
    for prob in probabilities:
        position = prob*(n-1)
        lower = np.floor(position).astype('int64')
        upper = np.ceil(position).astype('int64')
        def order_stat(target):
            lo, hi = np.zeros(len(weights),'int64'), np.full(len(weights),len(support)-1,'int64')
            for _ in range(int(np.ceil(np.log2(len(support))))):
                mid = (lo+hi)//2
                greater = np.einsum('ij,ij->i',ranks[mid],weights) <= target
                lo = np.where(greater, mid+1, lo)
                hi = np.where(greater, hi, mid)
            assert (lo == hi).all()
            return support[lo]
        left = order_stat(lower)
        right = order_stat(upper)
        values.append(left+(position-lower)*(right-left))
    return np.array(values)


def ci(row, name, estimates):
    if np.isfinite(estimates).any():
        low, high = np.quantile(estimates,[.025,.975])
    else:
        low = high = np.nan
    row[name+'_pointwise_boot_lo95_ms'] = low
    row[name+'_pointwise_boot_hi95_ms'] = high


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    draws=np.random.default_rng(2109).integers(20,size=(10000,20))
    weights=np.stack([np.bincount(draw,minlength=20) for draw in draws])
    # First weight vector recovers the original pool, below checked against NumPy.
    weights=np.vstack([np.ones(20,'int64'),weights])
    rows=[]
    for path in sorted((args.input/'raw').glob('*.npz')):
        cohort,rate,deadline=path.stem.split('_')
        rec=dict(cohort=cohort,rate_parts_s=int(rate),deadline_ms=int(deadline))
        with np.load(path) as data:
            arms=[]
            for arm in ('eager','staged'):
                x=data[arm+'_command_ms'].astype('float64')
                arm_quant=bootstrap_quantiles(list(x),weights,(.5,.95))
                np.testing.assert_allclose(arm_quant[:,0],np.quantile(x,[.5,.95]))
                arms.append(arm_quant)
            estimates=arms[1]-arms[0]
            for k,name in enumerate(['pooled_command_median_diff','pooled_command_p95_diff']):
                rec[name+'_ms']=estimates[k,0]
                ci(rec,name,estimates[k,1:])
            medians0=np.median(data['eager_command_ms'],axis=1)
            medians1=np.median(data['staged_command_ms'],axis=1)
            avg_median=(weights @ (medians1-medians0))/weights.sum(axis=1)
            rec['mean_seed_median_diff_ms']=avg_median[0]
            ci(rec,'mean_seed_median_diff',avg_median[1:])
            common=(~data['defect'].astype(bool)) & (data['eager_state']==1) & (data['staged_state']==1)
            diff=data['staged_command_ms'].astype('float64')-data['eager_command_ms'].astype('float64')
            delta=[v[mask] for v,mask in zip(diff,common)]
            q=bootstrap_quantiles(delta,weights,(.5,))[0]
            if common.any():
                np.testing.assert_allclose(q[0], np.median(diff[common]))
            rec['median_paired_common_good_diff_ms']=q[0]
            ci(rec,'median_paired_common_good_diff',q[1:])
        rows.append(rec)
    out=pd.DataFrame(rows).sort_values(['cohort','rate_parts_s','deadline_ms'])
    assert len(out)==24
    args.output.mkdir(exist_ok=True,parents=True)
    out.to_csv(args.output/'latency_quantile_intervals.csv',index=False,float_format='%.9g')


if __name__=='__main__':
    main()
