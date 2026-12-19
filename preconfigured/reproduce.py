"""Verify the compact V5 release, replay the comparisons and check numerical files."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from itertools import zip_longest
from pathlib import Path
import subprocess
import sys

from audit_counts import audit

ROOT = Path(__file__).resolve().parent
V5 = ROOT/'v5study'
V2 = ROOT.parent/'revision_v2'
V3 = ROOT.parent/'revision_v3'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def check_release():
    lines=(ROOT/'SHA256SUMS').read_text().splitlines()
    for line in lines:
        digest, filename = line.split('  ', 1)
        if sha(ROOT/filename) != digest:
            raise ValueError(f'Archived input/output has changed: {filename}')
    return len(lines)


def check_published(folder):
    a = audit(folder/'experiment/test_seeds.csv.gz', folder/'experiment/frozen_choices.csv')
    with (folder/'statistics/paired_contrasts.csv').open(newline='') as stream:
        matches = [r for r in csv.DictReader(stream) if r['rate']=='1100' and r['deadline']=='20'
                   and r['topology']=='both_local' and r['comparator']=='mix' and r['metric']=='cost']
    if len(matches)!=1 or not math.isclose(a['primary_improvement_mix_minus_queue'],
                                           float(matches[0]['comparator_minus_queue']),abs_tol=1e-12):
        raise ValueError('Primary cost does not match its per-seed terminal counts.')
    return a


def compare_table(reference, repeat):
    opener = gzip.open if reference.suffix=='.gz' else open
    with opener(reference,'rt',newline='') as src, opener(repeat,'rt',newline='') as dst:
        for i,(x,y) in enumerate(zip_longest(csv.reader(src),csv.reader(dst))):
            if x == y:
                continue
            if x is None or y is None or len(x) != len(y):
                raise ValueError(f'Unequal shape: {reference.name}, row {i}')
            for left,right in zip(x,y):
                if left == right:
                    continue
                try:
                    if left.lstrip('-').isdigit() and right.lstrip('-').isdigit():
                        agrees = int(left)==int(right)
                    else:
                        agrees = math.isclose(float(left),float(right),rel_tol=1e-11,abs_tol=1e-11)
                except ValueError:
                    agrees = False
                if not agrees:
                    raise ValueError(f'Result mismatch: {reference.name}, row {i}: {left} versus {right}')


def cmd(file,*args,env):
    subprocess.run([sys.executable,str(file),*map(str,args)],check=True,env=env)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true',help='Verify release and reconstruct primary cost from delivered counts.')
    parser.add_argument('--out',type=Path,default=Path('rerun'),help='New output directory for a complete replay.')
    parser.add_argument('--workers',type=int,default=4,help='Parallel replay threads.')
    args=parser.parse_args()
    if args.workers<1:
        parser.error('Choose at least one replay thread.')
    print(f'Verified {check_release()} archived files.',flush=True)
    reference=ROOT/'published'
    init=check_published(reference)
    print(f"Primary J_mix minus J_queue from integer counts: {init['primary_improvement_mix_minus_queue']:+.8f}",flush=True)
    if args.check_only:
        return
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    env={**os.environ,'V5_V2_SOURCE':str(V2),'MPLBACKEND':'Agg','PYTHONDONTWRITEBYTECODE':'1'}
    cmd(V5/'sim/validate_sim.py','--v2',V2,'--v3',V3,'--out',out/'engine_parity.json',env=env)
    cmd(V5/'experiment/run_experiment.py','--output',out/'experiment','--workers',args.workers,env=env)
    cmd(V5/'yoke/run_yoke.py','--v2',V2,'--out',out/'yoke',env=env)
    cmd(V5/'image_sensitivity/resample.py','--out',out/'image_sensitivity','--workers',args.workers,
        '--frozen',out/'experiment/frozen_choices.csv',env=env)
    cmd(V5/'statistics/analyze.py','--inputs',out/'experiment','--out',out/'statistics',env=env)
    cmd(V5/'statistics/figures.py','--results',out/'statistics','--design',out/'experiment/frozen_choices.csv',
        '--yoke',out/'yoke/yoke_contrasts.csv',env=env)
    n=0
    for ref in sorted(reference.rglob('*')):
        if ref.name.endswith(('.csv','.csv.gz')):
            compare_table(ref,out/ref.relative_to(reference));n+=1
    repeat=check_published(out)
    (out/'primary_count_audit.json').write_text(json.dumps(repeat,indent=2)+'\n')
    print(f'Compared {n} complete numerical tables. Results and figure: {out}',flush=True)


if __name__=='__main__':
    main()
