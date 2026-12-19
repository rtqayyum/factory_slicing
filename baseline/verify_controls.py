"""Regenerate the supplementary queue interventions and the panel-clock experiment."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import shutil
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent
ENV = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
       'OMP_NUM_THREADS': '1', 'MPLBACKEND': 'Agg', 'PYTHONDONTWRITEBYTECODE': '1'}


def match_rows(actual, expected):
    keys = list(expected.columns)
    observed = actual[keys].sort_values(keys).reset_index(drop=True)
    archived = expected.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(observed, archived, check_exact=True, check_dtype=False)
    return len(observed)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, help='fresh directory to retain regenerated numerical controls')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    with TemporaryDirectory(prefix='inspection-controls-') as path:
        scratch = Path(path)
        base = scratch/'review_inputs/inspection_study'
        for cohort, directory in [('MANTA', 'results'), ('Real-IAD', 'realiad/results')]:
            shutil.copytree(ROOT/'sources/derived'/cohort, base/directory)
        out = scratch/'mechanism-results'
        subprocess.run([sys.executable, ROOT/'refocus/mechanism/run_ablation.py', scratch,
                        ROOT/'refocus/analysis/inputs/queue_seed_counts.csv.gz', out,
                        '--workers', str(args.workers)], env=ENV, check=True)
        mechanism = pd.read_csv(out/'seed_counts.csv.gz')
        selected = mechanism.query('rate_parts_s == 1100 and calibration == "legacy_pooled_5pct"')
        controls = ROOT/'directcmp/checks/inputs'
        count = match_rows(selected, pd.read_csv(controls/'busy_counts.csv.gz'))
        shutil.copytree(ROOT/'refocus/trace', scratch/'trace')
        subprocess.run([sys.executable, scratch/'trace/replay_cadence.py'], env=ENV, check=True)
        trace_rows = match_rows(pd.read_csv(scratch/'trace/results/cadence_seed_counts.csv.gz'),
                                pd.read_csv(controls/'cadence_counts.csv.gz'))
        shutil.copytree(ROOT/'refocus/controls',scratch/'cost')
        subprocess.run([sys.executable, scratch/'cost/check_controls.py'], env=ENV, check=True)
        pd.testing.assert_frame_equal(pd.read_csv(ROOT/'refocus/controls/control_cost.csv'),
                                     pd.read_csv(scratch/'cost/control_cost.csv'),check_exact=True)
        if args.output:
            target = args.output.resolve()
            target.mkdir(exist_ok=False, parents=True)
            for name in ("seed_counts.csv.gz", "verification.json"):
                candidate = out / name
                if candidate.is_file():
                    shutil.copyfile(candidate, target / ("two_wave_" + name))
            shutil.copyfile(scratch / "trace/results/cadence_seed_counts.csv.gz", target / "cadence_seed_counts.csv.gz")
            shutil.copyfile(scratch / "trace/results/checks.json", target / "cadence_verification.json")
            shutil.copyfile(scratch / "cost/control_cost.csv", target / "control_cost.csv")
        print(f'Verified {count} busy-link rows, {trace_rows} panel-clock rows and the control-cost table.')


if __name__ == '__main__':
    main()
