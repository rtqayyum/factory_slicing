"""Matched five-camera workloads with a dynamic admission-time FIFO scheduler.

Rates are parts per second and Mbit/s; all event times are milliseconds. The
only per-arrival switch input is already-reserved service on the shared FIFO.
"""
import ctypes
import functools
import os
from pathlib import Path
import subprocess
import tempfile
import threading

import numpy as np
from numpy.ctypeslib import ndpointer
import pandas as pd
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'

@functools.lru_cache(maxsize=2)
def _tables(cohort):
    base = DATA / cohort
    rows = pd.read_csv(base/'predictions.csv.gz').query("split == 'random'").copy()
    if not rows.groupby('idx')['stage'].nunique().eq(1).all():
        raise ValueError('Part identity appeared in multiple partitions.')
    schedule = pd.read_csv(base/'schedules.csv').query("split == 'random'").set_index('product').sort_index()
    profiles = pd.read_csv(base/'runtime.csv.gz')
    names = schedule.index.to_numpy().astype(str)
    times = {p: np.array([r.loc[r.camera.eq(v),'ms'].to_numpy()[:16] for v in range(5)])
             for p,r in profiles.groupby('product')}
    return rows,schedule,names,np.array([times[p] for p in names])

def _rank_cut(values,epsilon=.05,delta=.05):
    scores=np.sort(values)
    eligible=np.flatnonzero(binom.cdf(np.arange(len(scores)),len(scores),epsilon)<=delta)
    return int(scores[eligible[-1]]) if len(eligible) else 0

@functools.lru_cache(maxsize=None)
def load_pool(cohort,stage='test',detector='boost'):
    """Frozen cutoff by cohort+detector; part/stage are independently identified."""
    if cohort not in ('MANTA','Real-IAD') or stage not in ('fit','design','cal','test') or detector not in ('boost','compact','corner'):
        raise ValueError('Unknown cohort, partition or detector')
    rows,sch,names,profiles=_tables(cohort)
    selected=rows.loc[rows.stage.eq(stage)]
    qb=selected.pivot(index='idx',columns='camera',values=detector).sort_index()
    meta=selected.drop_duplicates('idx').set_index('idx').loc[qb.index]
    calibration=rows.loc[rows.stage.eq('cal') & rows.bad.eq(1)].pivot(index='idx',columns='camera',values=detector)
    cut=_rank_cut(np.rint(calibration.to_numpy()*255).astype('int32').sum(1))
    score=np.rint(qb.to_numpy()*255).astype('int32')
    if not np.isfinite(qb.to_numpy()).all() or score.shape[1]!=5:
        raise ValueError('Incomplete five-view record')
    if detector=='boost' and cut != int(sch.cut.unique().item()):
        raise ValueError('Frozen cutoff differs from archive')
    active=sch.loc[meta['product']]
    return dict(scores=score,bad=meta.bad.to_numpy('uint8'),ids=qb.index.to_numpy(),
                names=names,indices=np.searchsorted(names,meta['product']).astype('int32'),
                profiles=profiles,masks=active.timer_mask.to_numpy('int32'),
                timers=active.timer_fraction.to_numpy('float64'),cut=cut)

def make_trace(pool,seed,rate,n=3500):
    """Bootstrap presentations with the same RNG ordering as the archived study."""
    rng=np.random.default_rng(30011+seed)
    ids=rng.integers(len(pool['bad']),size=n)
    arrivals=np.cumsum(rng.exponential(1000/rate,n))
    uniform=rng.random((n,5))
    samples=rng.integers(0,16,(n,5))
    products=pool['indices'][ids]
    times=pool['profiles'][products[:,None],np.arange(5),samples]
    return dict(ids=ids,arrival=arrivals,scores=pool['scores'][ids],runtime=times,uniform=uniform,
                bad=pool['bad'][ids],indices=products,masks=pool['masks'][ids],timers=pool['timers'][ids])

_compile_lock=threading.Lock()
_build=None
_backend=None

def _engine():
    global _backend,_build
    with _compile_lock:
        if _backend is None:
            _build=tempfile.TemporaryDirectory(prefix='camera_fifo_')
            binary=Path(_build.name)/'engine.so'
            subprocess.run([os.getenv('CXX','g++'),'-O3','-std=c++17','-fPIC','-shared',str(HERE/'fifo.cpp'),'-o',str(binary)],check=True)
            _backend=ctypes.CDLL(str(binary)).simulate
            _backend.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_double,ctypes.c_double,
                               ctypes.c_int,ctypes.c_double,ctypes.c_bool,ctypes.c_bool]
            _backend.argtypes += [ndpointer(dtype=t,flags='C_CONTIGUOUS') for t in
                                 ('float64','int32','float64','uint8','int32','float64','int32','float64',
                                  'uint8','float64','int32','float64','uint8')]
            _backend.restype=ctypes.c_int
        return _backend

def _vector(x,n,dtype):
    if np.ndim(x)==0:return np.full(n,x,dtype)
    x=np.ascontiguousarray(x,dtype=dtype)
    if x.shape!=(n,):raise ValueError('One policy parameter per arriving part required.')
    return x

def run(trace,cut,deadline,mask_low,timer_low,mask_high=None,timer_high=None,switch_ms=0.0,
        capacity=2.0, loss=.02, poll_bytes=32, compute=1.0, unconditional=False):
    """Use high branch when the observed drain at admission is >= switch_ms.

    A mask ranges from 1 through 31, with one bit per camera. Timer values are
    fractions of the deadline, or -1 for complete first-group feedback (fallback
    at .75 of the deadline). A full mask never starts a timer. Only scored
    output should be aggregated (the caller slices away the warm-up).
    """
    n=len(trace['arrival'])
    if n<=0 or not 0<=loss<=1 or capacity<=0 or compute<0 or poll_bytes<0 or deadline<=0:
        raise ValueError('Invalid workload or link settings')
    dynamic=mask_high is not None
    if dynamic!=(timer_high is not None):raise ValueError('Provide both high-branch parameters')
    lo=_vector(mask_low,n,'int32'); lt=_vector(timer_low,n,'float64')
    hi=_vector(mask_high,n,'int32') if dynamic else lo
    ht=_vector(timer_high,n,'float64') if dynamic else lt
    if min(lo.min(),hi.min())<1 or max(lo.max(),hi.max())>31:raise ValueError('Invalid mask')
    at=np.ascontiguousarray(trace['arrival'],'float64')
    q=np.ascontiguousarray(trace['scores'],'int32')
    rt=np.ascontiguousarray(trace['runtime']*compute,'float64')
    ok=np.ascontiguousarray(trace['uniform']>=loss,'uint8')
    if any(a.shape!=(n,5) for a in (q,rt,ok)) or np.any(np.diff(at)<0) or np.any(rt<0):raise ValueError('Invalid trace dimensions or times')
    state=np.zeros(n,'uint8'); t=np.full(n,np.nan); b=np.zeros(n,'int32')
    backlog=np.zeros(n,'float64'); high=np.zeros(n,'uint8')
    err=_engine()(n,int(cut),float(deadline),float(capacity),float(switch_ms),int(poll_bytes),1.0,
                  bool(unconditional),dynamic,at,q,rt,ok,lo,lt,hi,ht,state,t,b,backlog,high)
    if err:raise RuntimeError(f'FIFO invariant failed ({err})')
    return dict(state=state,time=t,bytes=b,backlog=backlog,high=high)
