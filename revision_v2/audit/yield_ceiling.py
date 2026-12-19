"""Compute the exact no-deadline good-yield ceiling over all 32 survivor masks."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'research'))
from engine import load_pool


def upper_yield(scores, cutoff, loss):
    if scores.ndim!=2 or scores.shape[1]!=5 or len(scores)==0 or not 0<=loss<=1:
        raise ValueError('Expected five scores per good part and an erasure probability in [0,1].')
    bound=0.
    for bits in range(32):
        columns=[v for v in range(5) if bits & (1<<v)]
        k=len(columns)
        maximum=scores[:,columns].sum(axis=1) + (5-k)*255
        bound+=(1-loss)**k * loss**(5-k) * (maximum<cutoff).mean()
    return bound


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'yield_ceiling.csv')
    args=parser.parse_args()
    rows=[]
    for name in ['MANTA','Real-IAD']:
        for method in ['boost','compact','corner']:
            for stage in ['design','test']:
                pool=load_pool(name,stage,method)
                scores=pool['scores'][pool['bad']==0]
                cutoff=pool['cut']
                fully_observed=(scores.sum(axis=1)<cutoff).mean()
                np.testing.assert_allclose(upper_yield(scores,cutoff,0),fully_observed)
                assert upper_yield(scores,cutoff,1)==0
                previous=1.
                for loss in [0.,.01,.02,.05,.10]:
                    value=upper_yield(scores,cutoff,loss)
                    assert 0<=value<=previous+1e-12
                    if cutoff<=255:
                        np.testing.assert_allclose(value,fully_observed*(1-loss)**5)
                    rows.append({'cohort':name,'stage':stage,'detector':method,'n_good':len(scores),
                                 'cutoff':cutoff,'erasure_probability':loss,
                                 'complete_good_yield':fully_observed,'upper_good_yield':value})
                    previous=value
    args.output.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output,index=False,float_format='%.10f')
    print('Verified ceiling at zero and unit loss, monotonicity, and the five-required-views specialization.')
if __name__=='__main__':
    main()
