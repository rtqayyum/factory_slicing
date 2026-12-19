"""Verify substantive edge cases in the new operating-point screen."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_guard import margins, REL_E, REL_Y

def main():
    # Each entry is n, good, defective, good passes, defective passes, timeouts, bytes.
    # When only all-five absolute rates are well estimated, a paired candidate can still
    # violate a relative margin despite satisfying both absolute requirements.
    a=np.array([[200,100,100,90,2,8,40000],[200,100,100,89,3,7,32000]])
    m=margins(a)
    np.testing.assert_allclose(m[0,2:],[REL_Y,REL_E])
    assert m[1,0]>0 and m[1,1]>0 and m[1,2]>0 and m[1,3]<0
    root=Path(__file__).resolve().parent/'results'
    b=pd.read_csv(root/'development_bounds.csv')
    columns=[name for name in b if name.endswith('_lower')]
    assert ((b[columns]>=-1e-12).all(axis=1)==b.bound_pass).all()
    assert (b.bound_pass<=b.point_pass).all()
    assert len(b)==180 and set(b.cohort)=={'Real-IAD'}
    c=pd.read_csv(root/'frozen_choices.csv')
    impossible=c[(c.cohort=='MANTA')&(c.screen!='archived_point')]
    assert impossible.arm.eq('all').all() and (~impossible.qualified).all()
    assert impossible.fallback_reason.eq('erasure_ceiling').all()
    e=pd.read_csv(root/'evaluation.csv')
    for _,g in e.groupby(['stage','cohort','rate','deadline']):
        assert g[['n','good','bad']].drop_duplicates().shape[0]==1
    print('Screen margins, multiplicity-screen gates, erasure rejection and paired test denominators verified.')
if __name__=='__main__':main()
