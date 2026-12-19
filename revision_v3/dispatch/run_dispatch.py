"""Explicit first-wave multicast on the shared FIFO at frozen operating rules."""
import argparse
import ctypes
from pathlib import Path
import os
import sys
import subprocess
import tempfile
import numpy as np
import pandas as pd
from numpy.ctypeslib import ndpointer

HERE=Path(__file__).resolve().parent
parent=Path(os.environ.get('V2_ROOT', HERE.parents[1]/'revision_v2'))
sys.path[:0]=[str(parent/'primary'),str(parent/'research')]
from engine import load_pool,make_trace,run
from study import fit_orders,prepare,metrics
SEEDS=range(20)
OUTPUT=HERE/'results'
PARAMETERS=[(amount,path) for amount in (8,32,64) for path in (0.,.25,1.)]
BASE='preannounced'
WEIGHTS=(5.,.1,.25)
FIELDS=('good','bad','gr','br','to','nbytes','n','dispatches','high')

def compile_engine(tmp):
    lib=Path(tmp)/'dispatch.so'
    subprocess.run([os.getenv('CXX','g++'),'-O3','-std=c++17','-fPIC','-shared',
                    str(HERE/'fifo_dispatch.cpp'),'-o',str(lib)],check=True)
    fn=ctypes.CDLL(str(lib)).simulate_dispatch
    fn.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_bool,ctypes.c_bool,
                 ctypes.c_int,ctypes.c_double]+[ndpointer(dtype=d,flags='C_CONTIGUOUS') for d in
          ['float64','int32','float64','uint8','int32','float64','int32','float64',
           'uint8','float64','int32','float64','uint8','uint8','uint8']]
    fn.restype=ctypes.c_int
    return fn

def replay(fn,tr,cut,D,low,high=None,threshold=0,command=None):
    n=len(tr['arrival'])
    dynamic=high is not None
    hi=high if dynamic else low
    def vector(v,dtype):
        return np.ascontiguousarray(np.broadcast_to(v,(n,)),dtype=dtype)
    return_data={k:np.zeros(n,dtype) for k,dtype in [
        ('state','uint8'),('time','float64'),('bytes','int32'),('backlog','float64'),
        ('high','uint8'),('dispatches','uint8'),('polls','uint8')]}
    error=fn(n,int(cut),D,threshold,dynamic,command is not None,*(command or (0,0.)),
        np.ascontiguousarray(tr['arrival'],'float64'),np.ascontiguousarray(tr['scores'],'int32'),
        np.ascontiguousarray(tr['runtime'],'float64'),np.ascontiguousarray(tr['uniform']>=.02,'uint8'),
        vector(low[0],'int32'),vector(low[1],'float64'),vector(hi[0],'int32'),vector(hi[1],'float64'),
        *return_data.values())
    if error:raise ValueError('Invalid replay state '+str(error))
    return return_data

def schedule(arm,blocks,D):
    if arm in blocks:return blocks[arm],None,0.
    group,side,pct=arm.split('_')
    lo,hi=('all',group) if side=='busy' else (group,'all')
    return blocks[lo],blocks[hi],D*int(pct)/100.

def aggregate(arr):
    good,bad,gr,br,to,nbytes,n,starts,high=arr.T
    y,e,b,t=gr/good,br/bad,nbytes/n,to/n
    return np.column_stack([100*y,100*e,b,100*t,1-y+5*e+.1*b/265.+.25*t,100*starts/n,100*high/n])

def checks(fn):
    tr={'arrival':np.zeros(1),'scores':np.array([[20,0,0,0,0]]),'runtime':np.zeros((1,5)),
        'uniform':np.ones((1,5))}
    for cut,expected,nbyte,t in [(12,2,8+53,1.494),(100,1,8+265+32,4.682)]:
        obs=replay(fn,tr,cut,10,(1,-1),command=(8,.25))
        assert obs['state'][0]==expected and obs['bytes'][0]==nbyte
        if expected==2:np.testing.assert_allclose(obs['time'][0],t)
    x=replay(fn,tr,12,1,(1,.25),command=(32,1.))
    assert x['state'][0]==0 and x['dispatches'][0]==0 and x['polls'][0]==0 and x['bytes'][0]==0
    # Long command path passes the 1/4-budget alarm. Release cannot predate the selector arrival.
    tr['scores'][:]=0
    y=replay(fn,tr,12,6,(1,.25),command=(32,2.))
    assert y['dispatches'][0]==1 and y['polls'][0]==1 and y['time'][0]>=2.128+1.0
    # With no reservations, bypass and a zero-byte, zero-path packet coincide.
    j=replay(fn,tr,12,10,(31,0));k=replay(fn,tr,12,10,(31,0),command=(0,0.))
    np.testing.assert_array_equal(j['bytes'],k['bytes'])
    np.testing.assert_array_equal(j['time'],k['time'])

def run_all(out):
    out.mkdir(parents=True,exist_ok=True)
    cohort='Real-IAD';pool=load_pool(cohort)
    orders=fit_orders(load_pool(cohort,'fit'))
    rules=pd.read_csv(parent/'primary/results/selected_rules.csv').query(
        "cohort=='Real-IAD' and rate==1100 and scenario=='reference'").set_index('deadline')
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        fn=compile_engine(tmp);checks(fn)
        for seed in SEEDS:
            trace=make_trace(pool,seed,1100,n=3500)
            blocks=prepare(trace,pool,orders,seed)
            for D in (10,20):
                for role,arm in [('dynamic',rules.loc[D,'arm']),('static',rules.loc[D,'static_arm'])]:
                    lo,hi,th=schedule(arm,blocks,D)
                    for command in [None]+PARAMETERS:
                        res=replay(fn,trace,pool['cut'],D,lo,hi,th,command)
                        if command is None:
                            v=run(trace,pool['cut'],D,*lo,
                                  *(hi if hi else (None,None)),switch_ms=th)
                            for field in ('state','time','bytes','backlog','high'):
                                np.testing.assert_array_equal(v[field],res[field])
                        obs=metrics(trace,res)
                        rows.append(dict(seed=seed,deadline=D,role=role,arm=arm,
                            command_bytes=command[0] if command else 0,command_path_ms=command[1] if command else 0.,
                            dispatches=int(res['dispatches'][500:].sum()),polls=int(res['polls'][500:].sum()),
                            **obs))
    df=pd.DataFrame(rows)
    df.to_csv(out/'dispatch_seeds.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    fields=['yield_pct','escape_pct','bytes_per_part','timeout_pct','cost','dispatch_pct','high_pct']
    end=[];effects=[];rng=np.random.default_rng(421901);draw=rng.integers(0,20,(6000,20))
    for D in [10,20]:
        for amount,path in [(0,0.)]+PARAMETERS:
            for comp in ['static_preannounced','both_dispatched']:
                def get(role):
                    cb=amount if role=='dynamic' or comp=='both_dispatched' else 0
                    cp=path if cb else 0.
                    sub=df[(df.deadline==D)&df.role.eq(role)&df.command_bytes.eq(cb)&df.command_path_ms.eq(cp)].sort_values('seed')
                    assert len(sub)==20 and list(sub.seed)==list(SEEDS)
                    return sub.loc[:,FIELDS].to_numpy()
                a,b=get('dynamic'),get('static')
                assert np.array_equal(a[:,:2],b[:,:2])
                aa=aggregate(a.sum(axis=0,keepdims=True))[0]
                bb=aggregate(b.sum(axis=0,keepdims=True))[0]
                for which,data in [('queue_switch',aa),('selected_static',bb)]:
                    end.append(dict(deadline=D,command_bytes=amount,path_ms=path,comparison=comp,role=which,**dict(zip(fields,data))))
                delta=aa-bb
                dv=aggregate(a[draw].sum(axis=1))-aggregate(b[draw].sum(axis=1))
                l,u=np.quantile(dv,[.025,.975],axis=0)
                for j,key in enumerate(fields):
                    effects.append(dict(deadline=D,command_bytes=amount,path_ms=path,comparison=comp,
                                        metric=key,delta=delta[j],lo=l[j],hi=u[j]))
    pd.DataFrame(end).to_csv(out/'dispatch_cells.csv',index=False)
    delta=pd.DataFrame(effects)
    delta.to_csv(out/'dispatch_contrasts.csv',index=False)
    print('Verified 80 bypass arm-seed runs against the V2 event engine. Wrote',len(df),'arm-seed records.')
    print(delta.query("metric=='cost' and path_ms in [0.0,0.25]")[['deadline','command_bytes','path_ms','comparison','delta','lo','hi']].to_string(index=False))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args()
    run_all(args.output)
