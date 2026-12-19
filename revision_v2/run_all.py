"""Verify the distributed package or reproduce its numerical outputs in a fresh directory."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parent
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--verify-only',action='store_true',help='Check all packaged file digests.')
    ap.add_argument('--workers',type=int,default=3)
    ap.add_argument('--output',type=Path,help='Save regenerated V2 tables, analytical checks and figures to a new folder.')
    args=ap.parse_args()
    if args.workers<1:ap.error('--workers must be positive')
    for row in (ROOT/'SHA256SUMS').read_text().splitlines():
        expected,name=row.split('  ',1)
        if digest(ROOT/name)!=expected:raise ValueError('Checksum mismatch: '+name)
    print('All distributed file checksums match.',flush=True)
    if args.verify_only:return
    if args.output and args.output.exists():ap.error('--output must name a new directory')
    import pandas as pd
    outputs=sorted(p.relative_to(ROOT) for pat in [
      'primary/results/*','sensitivity/results/*','detector/outputs/*','edf/results/*','confirmation/results/*',
      'audit/image_intervals.csv','audit/yield_ceiling.csv','research/verification_engine.json']
      for p in ROOT.glob(pat) if p.name.endswith(('.csv','.csv.gz','.json')))
    with TemporaryDirectory(prefix='inspection_v2_') as tmp:
        w=Path(tmp)/'work'
        shutil.copytree(ROOT,w,ignore=shutil.ignore_patterns('__pycache__','.git','SHA256SUMS'))
        for name in outputs:(w/name).unlink()
        def run(name,*args,cwd=w):
            env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MPLBACKEND':'Agg','PYTHONDONTWRITEBYTECODE':'1'}
            subprocess.run([sys.executable,name,*map(str,args)],cwd=cwd,env=env,check=True)
        run('research/check_engine.py')
        run('primary/run.py','--workers',args.workers)
        run('edf/run_edf.py')
        run('edf/compare.py')
        run('confirmation/run.py')
        run('sensitivity/run_sensitivity.py')
        run('detector/transfer.py','--workers',args.workers)
        run('audit/verify_selection.py')
        run('audit/yield_ceiling.py')
        run('audit/image_bootstrap.py','--workers',args.workers)
        run('figures_v2.py')
        for name in outputs:
            a,b=ROOT/name,w/name
            if name.name.endswith(('.csv','.csv.gz')):
                pd.testing.assert_frame_equal(pd.read_csv(a),pd.read_csv(b),rtol=1e-8,atol=1e-8)
            else:
                assert a.read_bytes()==b.read_bytes(),name
        if args.output:
            args.output.mkdir(parents=True)
            charts=[q.relative_to(w) for q in w.rglob('*.pdf')]
            for name in [*outputs,*charts]:
                dst=args.output/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(w/name,dst)
        print(f'Rebuilt and verified {len(outputs)} V2 result files.',flush=True)
if __name__=='__main__':main()
