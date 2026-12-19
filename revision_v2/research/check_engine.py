"""Regression against the archived FIFO implementation and count table.

By default checks all 960 (cohort, rate, budget, seed, schedule) records. It
compares every scored presentation's first action, latency and charged bytes.
"""
import ctypes
import itertools
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from numpy.ctypeslib import ndpointer
from engine import HERE, load_pool, make_trace, run

def v1_engine(where):
    so=where/'replay_v1.so'
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(HERE/'reference/v1_fifo.cpp'),'-o',str(so)],check=True)
    fn=ctypes.CDLL(str(so)).simulate
    fn.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_int,ctypes.c_bool,ctypes.c_int]
    fn.argtypes += [ndpointer(dtype=t,flags='C_CONTIGUOUS') for t in
        ('float64','int32','float64','uint8','uint8','int32','float64','int64','uint8','float64','int32')]
    return fn

def main():
    source_hashes=json.loads((HERE/'data/archive_digests.json').read_text())
    for cohort, files in source_hashes.items():
        for filename,digest in files.items():
            assert hashlib.sha256((HERE/'data'/cohort/filename).read_bytes()).hexdigest()==digest
    expected=pd.read_csv(HERE/'reference/v1_counts.csv.gz').set_index(
        ['cohort','seed','rate_parts_s','deadline_ms','policy'])
    pools={c:load_pool(c) for c in ('MANTA','Real-IAD')}
    runs=itertools.product(pools,(250,900,1100),(5,10,15,20),range(20))
    n=3500
    def work(job):
        cohort,rate,deadline,seed=job
        p=pools[cohort]
        trace=make_trace(p,seed,rate,n)
        cut=p['cut']
        for staged in (False,True):
            m=trace['masks'] if staged else np.full(n,31,'int32')
            t=trace['timers'] if staged else np.zeros(n)
            new=run(trace,cut,deadline,m,t)
            states=np.zeros(n,'uint8')
            times=np.zeros(n); wire=np.zeros(n,'int32')
            counts=np.zeros(10,'int64')
            err=v1(n,500,deadline,32,True,cut,trace['arrival'],trace['scores'],
                   trace['runtime'],(trace['uniform']>=.02).astype('uint8'),trace['bad'],
                   m,t,counts,states,times,wire)
            assert err==0
            s=slice(500,None)
            for x,y in [(new['state'][s],states[s]),(new['time'][s],times[s]),(new['bytes'][s],wire[s])]:
                np.testing.assert_array_equal(x,y)
            row=expected.loc[(cohort,seed,rate,deadline,'staged_queued_32B' if staged else 'eager')]
            columns=['intact','defective','intact_released','defective_released','reports_requested','polls_issued',
                     'polls_admitted','reports_sent','full_intact_releasable','full_defective_releasable']
            np.testing.assert_array_equal(counts,row[columns].to_numpy(dtype='int64'))
        return 2
    with tempfile.TemporaryDirectory() as tmp:
        v1=v1_engine(Path(tmp))
        with ThreadPoolExecutor(max_workers=4) as threads:
            matches=sum(threads.map(work,runs))
    trace=make_trace(pools['Real-IAD'],101,1100,n=3000)
    def adaptive(z):
        return run(z,pools['Real-IAD']['cut'],10,31,0,z['masks'],z['timers'],switch_ms=.5)
    whole=adaptive(trace)
    assert 0<whole['high'].sum()<len(whole['high'])
    np.testing.assert_array_equal(whole['high'],whole['backlog']>=.5)
    small={k:v[:200] for k,v in trace.items()}
    prefix=adaptive(small)
    # Current branch depends exclusively on the history of already-arrived jobs.
    for k in ['high','backlog']:
        np.testing.assert_array_equal(prefix[k],whole[k][:200])
    # Decisions and labels for earlier arrivals never suppress already-launched reports.
    def simple(q):
        return dict(arrival=np.array([0.]),scores=np.array([q]),runtime=np.zeros((1,5)),
                    uniform=np.ones((1,5)))
    x=simple([20,0,0,0,0])
    a=run(x,12,10,1,-1)
    u=run(x,12,10,1,-1,unconditional=True)
    assert a['state'][0]==u['state'][0]==2 and a['bytes'][0]==53 and u['bytes'][0]==297
    out={'archived_seed_schedule_records':matches,'paired_action_time_byte_records':matches*(n-500),
         'array_comparison':'exact','adaptive_history_prefix_parts_checked':200,
         'unconditional_poll_and_postdecision_traffic_checked':True}
    (HERE/'verification_engine.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__': main()
