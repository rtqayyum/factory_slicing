"""Verify the Version 3 archive and regenerate the reported extension experiments."""
import argparse
import filecmp
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
V2 = HERE.parent/'revision_v2'
SUITES = ('guard', 'pareto', 'dispatch')


def verify_manifest(folder):
    rows = (folder/'SHA256SUMS').read_text().splitlines()
    for row in rows:
        expected, name = row.split('  ',1)
        with (folder/name).open('rb') as stream:
            digest = hashlib.file_digest(stream,'sha256').hexdigest()
        if digest != expected:
            raise ValueError(f'Archive checksum differs for {name}.')
    return len(rows)


def run_script(script, *args, env):
    print(f'Running {script.name}', flush=True)
    subprocess.run([sys.executable,str(script),*map(str,args)],check=True,env=env)


def compare_numerical(reference, observed):
    import numpy as np
    import pandas as pd

    if filecmp.cmp(reference,observed,shallow=False):
        return 'identical'
    # PDF generation times and compression metadata are not scientific outputs.
    # Numerical differences above roundoff, schema changes and missing values fail.
    if reference.suffix in ('.csv','.gz'):
        first = pd.read_csv(reference, float_precision='round_trip')
        second = pd.read_csv(observed, float_precision='round_trip')
        for column in first.select_dtypes(exclude='floating').columns:
            pd.testing.assert_series_equal(first[column],second[column],check_exact=True)
        pd.testing.assert_frame_equal(first,second,check_exact=False,rtol=1e-10,atol=1e-12)
    else:
        def compare(a,b):
            if isinstance(a,dict):
                assert isinstance(b,dict) and a.keys()==b.keys()
                for key in a:
                    compare(a[key],b[key])
            elif isinstance(a,list):
                assert isinstance(b,list) and len(a)==len(b)
                for x,y in zip(a,b):
                    compare(x,y)
            elif isinstance(a,float):
                np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-12)
            else:
                assert type(a)==type(b) and a==b
        compare(json.loads(reference.read_text()),json.loads(observed.read_text()))
    return 'equivalent'


def reproduce(output,workers):
    if output.exists():
        raise FileExistsError(f'Choose an unused output directory. {output} already exists.')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent,prefix='.factory-v3-') as temp:
        workspace=Path(temp)
        v2=V2
        v2_verified=verify_manifest(v2)
        v3=workspace/'v3study'
        v3.mkdir()
        for folder in (*SUITES,'audit'):
            shutil.copytree(HERE/folder,v3/folder,ignore=shutil.ignore_patterns('results','*.json','__pycache__'))
        env={**os.environ,'V2_ROOT':str(v2),'PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
        run_script(v3/'guard/run_guard.py','--workers',workers,env=env)
        run_script(v3/'guard/test_guard.py',env=env)
        run_script(v3/'pareto/run_pareto.py','--v2-root',v2,env=env)
        run_script(v3/'dispatch/run_dispatch.py',env=env)
        run_script(v3/'audit/check_v3.py','--v2-root',v2,'--output',v3/'audit/verification.json',env=env)
        results=workspace/'output'
        results.mkdir()
        same=0
        equivalent=0
        figures=0
        def copy_checked(file):
            nonlocal same,equivalent
            relative=file.relative_to(HERE)
            reproduced=v3/relative
            status=compare_numerical(file,reproduced)
            same+=status=='identical'
            equivalent+=status=='equivalent'
            target=results/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(reproduced,target)
        for suite in SUITES:
            expected=HERE/suite/'results'
            actual=v3/suite/'results'
            assert {f.name for f in expected.iterdir()}=={f.name for f in actual.iterdir() if f.suffix!='.pdf'}
            for file in sorted(expected.iterdir()):
                copy_checked(file)
        copy_checked(HERE/'audit/verification.json')
        for chart in v3.rglob('*.pdf'):
            shutil.copy2(chart,results/chart.relative_to(v3))
            figures+=1
        report={'v2_files_verified':v2_verified, 'bitwise_identical_numeric_and_audit_files':same,
                'float_equivalent_numeric_and_audit_files':equivalent, 'regenerated_figures':figures}
        (results/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
        results.rename(output)
        print(f'Outputs verified in {output}\n{json.dumps(report,indent=2)}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true',help='Check release SHA-256 hashes without re-running the study.')
    parser.add_argument('--workers',type=int,default=3,help='Positive number of workers for the confidence-screen replay.')
    parser.add_argument('--output',type=Path,default=HERE.parent/'reproduced_v3',help='New directory for reproduced outputs.')
    args=parser.parse_args()
    if args.workers<1:
        parser.error('--workers must be positive')
    checked=verify_manifest(HERE)
    print(f'Verified {checked} Version 3 release checksums.',flush=True)
    if not args.verify_only:
        reproduce(args.output.resolve(),args.workers)

if __name__=='__main__':
    main()
