"""Replay the archived schedules while recording each part's first determinate event."""
import argparse
import ctypes
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from numpy.ctypeslib import ndpointer
import pandas as pd

HERE = Path(__file__).resolve().parent
WARM, N = 500, 3500
SEEDS = range(20)
RATES = (250, 900, 1100)
DEADLINES = (5, 10, 15, 20)
COUNTERS = ['intact','defective','intact_released','defective_released','reports_requested',
            'polls_issued','polls_admitted','reports_sent','full_intact_releasable','full_defective_releasable']
KEY = ['cohort','seed','rate_parts_s','deadline_ms','policy']


def load_engine(tmp):
    target = tmp / 'queue.so'
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(HERE/'queue.cpp'),'-o',str(target)],check=True)
    fn = ctypes.CDLL(str(target)).simulate
    fn.argtypes = [ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_int,ctypes.c_bool,ctypes.c_int]
    fn.argtypes += [ndpointer(dtype=t,flags='C_CONTIGUOUS') for t in (
        'float64','int32','float64','uint8','uint8','int32','float64','int64','uint8','float64','int32')]
    fn.restype = ctypes.c_int
    return fn


def generate(pool,seed,rate):
    # Draws follow the order in the archived sweep. Compact product indices avoid
    # repeatedly reading and pivoting the original score and timing tables.
    rng = np.random.default_rng(30011+seed)
    ids = rng.integers(len(pool['bad']),size=N)
    arrivals = np.cumsum(rng.exponential(1000/rate,N))
    success = (rng.random((N,5))>=0.02).astype('uint8')
    samples = rng.integers(0,16,(N,5))
    runtime = pool['profiles'][pool['indices'][ids,None],np.arange(5),samples]
    return (ids,arrivals,pool['scores'][ids],runtime,success,pool['bad'][ids],pool['masks'][ids],pool['timers'][ids])


def run_cell(work,pools,engine,out):
    cohort,rate,deadline=work
    pool=pools[cohort]
    cutoff=int(pool['historical_cut'])
    assert cutoff=={'MANTA':12,'Real-IAD':615}[cohort]
    keep=slice(WARM,None)
    records={}
    rows=[]
    def retain(name,values):
        records.setdefault(name,[]).append(values[keep].copy())
    for seed in SEEDS:
        ids,arrival,scores,runtime,success,defect,masks,timers=generate(pool,seed,rate)
        full=(scores.sum(axis=1)<cutoff)
        retain('capture_index',ids.astype('int32'))
        retain('defect',defect)
        retain('full_pass',full)
        for policy in ('eager','staged'):
            staged = policy=='staged'
            counts=np.zeros(len(COUNTERS),'int64')
            states=np.zeros(N,'uint8')
            times=np.full(N,np.nan,'float64')
            charged=np.zeros(N,'int32')
            err=engine(N,WARM,deadline,32 if staged else 0,staged,cutoff,arrival,scores,runtime,success,defect,
                masks if staged else np.full(N,31,'int32'),timers if staged else np.zeros(N),
                counts,states,times,charged)
            if err:
                raise ValueError(f'Observer check or accounting check failed: {err}')
            assert np.isfinite(times[keep]).all()
            assert np.all(states[keep][~full[keep]] != 1)
            assert np.all(states[keep][full[keep]] != 2)
            assert np.all(times[keep][states[keep]==0] == deadline)
            assert counts[2] == ((states[keep]==1) & (defect[keep]==0)).sum()
            assert counts[3] == ((states[keep]==1) & (defect[keep]!=0)).sum()
            assert counts[7]*53 + (32 if staged else 0)*counts[6] == charged[keep].sum()
            for name,values in (('state',states),('command_ms',times),('wire_bytes',charged.astype('uint16'))):
                retain(f'{policy}_{name}',values)
            rows.append([cohort,seed,rate,deadline,'staged_queued_32B' if staged else 'eager',*counts])
    path=out/'raw'/f'{cohort}_{rate}_{deadline}.npz'
    np.savez_compressed(path,**{key:np.stack(items) for key,items in records.items()})
    return rows


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--output',type=Path,default=HERE/'results')
    args=ap.parse_args()
    out=args.output
    (out/'raw').mkdir(parents=True,exist_ok=True)
    input_dir=HERE/'inputs'
    pools={}
    for cohort in ('MANTA','Real-IAD'):
        with np.load(input_dir/f'{cohort}.npz') as z: pools[cohort]=dict(z)
    cells=[(cohort,rate,deadline) for cohort in pools for rate in RATES for deadline in DEADLINES]
    with tempfile.TemporaryDirectory() as td:
        engine=load_engine(Path(td))
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            runs=executor.map(lambda key:run_cell(key,pools,engine,out),cells)
            rows=[row for run in runs for row in run]
    frame=pd.DataFrame(rows,columns=KEY+COUNTERS).set_index(KEY).sort_index()
    archived=pd.read_csv(input_dir/'archive_counts.csv.gz').set_index(KEY).sort_index()[COUNTERS]
    pd.testing.assert_frame_equal(frame,archived,check_exact=True)
    frame.to_csv(out/'seed_counts.csv.gz',compression={'method':'gzip','mtime':0})
    receipt={
        'arm_seed_records_matching_archive':len(frame),'counters_matched_per_record':len(COUNTERS),
        'conditions':len(cells),'paired_presentations':len(cells)*len(SEEDS)*(N-WARM),
        'engine_sha256':digest(HERE/'queue.cpp'),'inputs_sha256':{p.name:digest(p) for p in sorted(input_dir.glob('*'))}
    }
    (out/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(f'{len(frame)} matched archive rows x {len(COUNTERS)} counters; saved {len(cells)} paired files.')


if __name__=='__main__':
    main()
