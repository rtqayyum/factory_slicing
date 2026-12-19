"""Compare FIFO versus nonpreemptive EDF on identical all-five packet offers."""
from pathlib import Path
from tempfile import TemporaryDirectory
import ctypes
import subprocess
import sys
import numpy as np
import pandas as pd
from numpy.ctypeslib import ndpointer

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'research'))
from engine import load_pool, make_trace, run

def load(tmp):
    target=Path(tmp)/'edf.so'
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(HERE/'service.cpp'),'-o',str(target)],check=True)
    fn=ctypes.CDLL(str(target)).dispatch
    fn.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_bool]+[
        ndpointer(dtype=t,flags='C_CONTIGUOUS') for t in
        ('float64','int32','float64','float64','uint8','float64','int32')]
    fn.restype=None
    return fn

def main():
    rows=[]
    with TemporaryDirectory() as tmp:
        call=load(tmp)
        for name in ['MANTA','Real-IAD']:
            pool=load_pool(name,stage='test',detector='boost')
            for rate in [250,900,1100]:
                for seed in range(20):
                    tr=make_trace(pool,seed,rate,n=3500)
                    n=len(tr['bad']);mask=np.full(n,31,np.int32);timer=np.zeros(n)
                    for d in [5,10,15,20]:
                        base=run(tr,pool['cut'],d,mask,timer)
                        for kind in ['FIFO','EDF']:
                            x=np.zeros(n,'uint8');t=np.full(n,float(d));b=np.zeros(n,'int32')
                            call(n,int(pool['cut']),float(d),kind=='EDF',
                                 np.ascontiguousarray(tr['arrival'],'float64'),np.ascontiguousarray(tr['scores'],'int32'),
                                 np.ascontiguousarray(tr['runtime'],'float64'),np.ascontiguousarray(tr['uniform'],'float64'),x,t,b)
                            if kind=='FIFO':
                                np.testing.assert_array_equal(x,base['state'])
                                np.testing.assert_array_equal(b,base['bytes'])
                                np.testing.assert_allclose(t,base['time'],atol=1e-9,rtol=0)
                            bad=tr['bad'][500:].astype(bool);decision=x[500:]
                            rows.append(dict(cohort=name,rate=rate,deadline=d,seed=seed,order=kind,
                                   good=int((~bad).sum()),defective=int(bad.sum()),good_released=int(((decision==1)&~bad).sum()),
                                   defective_released=int(((decision==1)&bad).sum()),timeouts=int((decision==0).sum()),
                                   bytes=int(b[500:].sum()),n=len(bad),median_ms=np.median(t[500:])))
    out=HERE/'results';out.mkdir(exist_ok=True)
    df=pd.DataFrame(rows)
    df.to_csv(out/'edf_seeds.csv',index=False)
    g=df.groupby(['cohort','rate','deadline','order'])[['good','defective','good_released','defective_released','timeouts','bytes','n']].sum()
    g['yield']=g.good_released/g.good;g['escape']=g.defective_released/g.defective
    g['timeout']=g.timeouts/g.n;g['bytes_per_part']=g.bytes/g.n
    g['J']=1-g['yield']+5*g.escape+0.10*g.bytes_per_part/265+0.25*g.timeout
    g.to_csv(out/'edf_cells.csv')
    print('Paired EDF/FIFO complete. All FIFO action states, decision times and byte counts reproduced.')
if __name__=='__main__':main()
