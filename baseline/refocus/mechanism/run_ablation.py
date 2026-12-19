"""Run the registered two-wave ablation on archived industrial capture scores."""
import argparse
import ctypes
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from numpy.ctypeslib import ndpointer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'source'))
import sweep


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_unconditional(temp):
    source = (HERE / 'source' / 'queue.cpp').read_text()
    branch = '        if (s.sum >= threshold || s.sum+255*(5-s.known) < threshold) return;'
    if source.count(branch) != 1:
        raise ValueError('Original score-dependent suppression branch not uniquely identified')
    filename = temp / 'unconditional.cpp'
    filename.write_text(source.replace(branch, '        // Issue the fallback poll even if the current evidence is already decisive.'))
    artifact = temp / 'unconditional.so'
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(filename),'-o',str(artifact)],check=True)
    return ctypes.CDLL(str(artifact)).simulate


def run_condition(key, data, original, unconditional):
    cohort, seed, rate = key
    inputs = data[cohort]
    arr, score, rt, loss, bad, bits, timer = sweep.trace(inputs, seed, rate)
    all_five = np.full(sweep.N, 31, 'int32')
    immediate = np.zeros(sweep.N)
    required_polls = int((bits[sweep.WARM:] != 31).sum())
    rows = []
    for calibration, cutoff in inputs[-1].items():
        for deadline in sweep.DEADLINES:
            for arm, engine, poll, shared, masks, clock in [
                ('eager',original,0,False,all_five,immediate),
                ('two_wave_unconditional',unconditional,32,True,bits,timer),
                ('staged_queued_32B',original,32,True,bits,timer),
            ]:
                counts = np.zeros(len(sweep.COUNTS), 'int64')
                err = engine(sweep.N,sweep.WARM,deadline,poll,shared,cutoff,arr,score,rt,loss,bad,masks,clock,counts)
                if err:
                    raise RuntimeError('Authorization or accounting violation')
                if arm == 'two_wave_unconditional' and (counts[5] != required_polls or counts[4] != (sweep.N-sweep.WARM)*5):
                    raise RuntimeError('The unconditional second wave did not request all remaining views')
                rows.append([cohort,seed,rate,deadline,calibration,cutoff,arm,poll,*counts])
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input_root',type=Path,help='inspection_project containing review_inputs/inspection_study')
    p.add_argument('archived_seed_counts',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--workers',type=int,default=3)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    base = args.input_root/'review_inputs'/'inspection_study'
    data = {cohort:sweep.read_input(folder) for cohort,folder in [('MANTA',base/'results'),('Real-IAD',base/'realiad'/'results')]}
    keys = [(cohort,seed,rate) for cohort in data for seed in sweep.SEEDS for rate in sweep.LOADS]
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        original = sweep.load_library(temp/'original.so')
        uncond = compile_unconditional(temp)
        uncond.argtypes, uncond.restype = original.argtypes, original.restype
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            runs = executor.map(lambda key:run_condition(key,data,original,uncond),keys)
            rows = [row for run in runs for row in run]
    observed = pd.DataFrame(rows,columns=sweep.COLS)
    id_cols = sweep.COLS[:-len(sweep.COUNTS)]
    archived = pd.read_csv(args.archived_seed_counts)
    original_arms = ['eager','staged_queued_32B']
    def checks(df):
        return df[df.policy.isin(original_arms)].set_index(id_cols)[sweep.COUNTS].sort_index()
    relevant, reference = checks(observed), checks(archived)
    pd.testing.assert_frame_equal(relevant,reference)
    observed.to_csv(args.output/'seed_counts.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    receipt = {
        'protocol_sha256':digest(HERE/'protocol.md'),
        'ablation_script_sha256':digest(Path(__file__)),
        'engine_source_sha256':digest(HERE/'source'/'queue.cpp'),
        'trace_source_sha256':digest(HERE/'source'/'sweep.py'),
        'archive_counts_sha256':digest(args.archived_seed_counts),
        'output_sha256':digest(args.output/'seed_counts.csv.gz'),
        'rows':len(observed),'reproduced_seed_arm_rows':len(reference),
        'counters_compared_per_row':len(sweep.COUNTS),
        'raw_source_sha256':{str(f.relative_to(base)):digest(f) for part in [base/'results',base/'realiad'/'results'] for f in (part/'schedules.csv',part/'runtime.csv.gz',part/'predictions.csv.gz')},
    }
    (args.output/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(f"Verified {len(reference)} archive rows × {len(sweep.COUNTS)} counters; wrote {len(observed)} matched arm-seed rows.")

if __name__=='__main__':
    main()
