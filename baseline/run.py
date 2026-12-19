"""Reproduce the paired fixed-policy replay and compare all reported numerical results."""
import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from check_inputs import check

BASE = Path(__file__).resolve().parent
ENV = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
       "OMP_NUM_THREADS": "1", "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"}


def check_numeric(reference, output):
    if reference.suffix == ".json":
        if json.loads(reference.read_text()) != json.loads(output.read_text()):
            raise ValueError(f"Changed metadata: {output}")
    elif reference.suffix == ".gz":
        if gzip.decompress(reference.read_bytes()) != gzip.decompress(output.read_bytes()):
            raise ValueError(f"Changed table: {output}")
    elif reference.name == "primary.csv":
        pd.testing.assert_frame_equal(pd.read_csv(reference), pd.read_csv(output), check_exact=True)
    elif reference.read_bytes() != output.read_bytes():
        raise ValueError(f"Changed table: {output}")


def reproduce(work, workers):
    expected = json.loads((BASE / "EXPECTED_RESULTS.json").read_text())
    for source in ("directcmp", "refocus"):
        shutil.copytree(BASE / source, work / source, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in expected:
        (work / name).unlink(missing_ok=True)

    def run(name, *args):
        subprocess.run([sys.executable, work / name, *map(str, args)], cwd=work, env=ENV, check=True)

    replay = work / "directcmp/replay/results"
    latency = work / "directcmp/latencyfig/results"
    run("directcmp/replay/check_observer.py")
    run("directcmp/replay/run.py", "--workers", workers)
    traces = json.loads((BASE / "RAW_TRACE_HASHES.json").read_text())
    for filename, fields in traces.items():
        with np.load(replay / "raw" / filename, allow_pickle=False) as data:
            if set(fields) != set(data.files):
                raise ValueError(f"Changed event fields: {filename}")
            for key, record in fields.items():
                array = data[key]
                observed = {"dtype": str(array.dtype), "shape": list(array.shape),
                            "sha256": hashlib.sha256(array.tobytes()).hexdigest()}
                if observed != record:
                    raise ValueError(f"Changed per-arrival data: {filename}, {key}")
    for script in ("replay/summarize", "metrics/compute", "metrics/verify_states", "host/analyze"):
        run(f"directcmp/{script}.py")
    for script in ("plot", "bootstrap"):
        run(f"directcmp/latencyfig/{script}.py", "--input", replay, "--output", latency)
    run("directcmp/checks/prepare.py")
    run("directcmp/checks/plot_controls.py")
    run("refocus/analysis/analyze.py")
    rows = pd.read_csv(work / "refocus/analysis/shared_link_cells.csv")
    rows.loc[rows.scenario_pct == 5].to_csv(work / "directcmp/comparison/data/primary.csv", index=False)
    run("directcmp/comparison/build_comparison.py")
    run("directcmp/comparison/prepare_discordance.py")
    for relative in expected:
        check_numeric(BASE / relative, work / relative)
    return {"raw_files_verified": len(traces), "event_arrays_verified": sum(map(len, traces.values())),
            "numerical_result_files_verified": len(expected)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, help="new output directory, outside baseline/")
    parser.add_argument("--verify-only", action="store_true", help="check the six deposited source tables and both frozen inputs")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not args.verify_only and args.output is None:
        parser.error("specify --output for a replay or --verify-only for an input check")
    receipt = {"input_checks": check()}
    if not args.verify_only:
        output = args.output.resolve()
        if output.is_relative_to(BASE):
            parser.error("choose an output directory outside baseline/")
        output.mkdir(parents=True, exist_ok=False)
        receipt.update(reproduce(output, args.workers))
        (output / "REPRODUCTION.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
