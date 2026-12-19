"""Reproduce V3 dispatch cells and check that arbitrary preassigned starts are executed exactly."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

from v5sim import compile_engine, replay, replay_mix, schedule

HERE = Path(__file__).resolve().parent
ARCHIVED_SHA256 = "8f9e2d84933435f1270565956244e6f9f5559136079a4e895c25d3180f5b47a4"


def validate(v2, v3):
    kernel_hash = hashlib.sha256((HERE / "fifo_dispatch.cpp").read_bytes()).hexdigest()
    assert kernel_hash == ARCHIVED_SHA256
    assert kernel_hash == hashlib.sha256((v3/"dispatch/fifo_dispatch.cpp").read_bytes()).hexdigest()
    sys.path[:0] = [str(v2/"primary"), str(v2/"research")]
    from engine import load_pool, make_trace, run
    from study import fit_orders, prepare, metrics
    original = pd.read_csv(v3/"dispatch/results/dispatch_seeds.csv.gz")
    assert len(original) == 800
    orders = fit_orders(load_pool("Real-IAD","fit"))
    pool = load_pool("Real-IAD")
    local_legacy_checks = preassigned_equivalence_checks = 0

    with tempfile.TemporaryDirectory() as tmp:
        fn = compile_engine(tmp)
        for seed, rows in original.groupby("seed"):
            trace = make_trace(pool, int(seed), 1100)
            blocks = prepare(trace, pool, orders, seed)
            for row in rows.itertuples():
                D = row.deadline
                command = (row.command_bytes, row.command_path_ms) if row.command_bytes else None
                low,high,threshold = schedule(row.arm,blocks,D)
                result = replay(fn, trace,pool["cut"],D,low,high,threshold,command)
                counts = metrics(trace,result)
                counts["dispatches"] = int(result["dispatches"][500:].sum())
                counts["polls"] = int(result["polls"][500:].sum())
                for name,value in counts.items():
                    # The stored CSV serializes the median to a decimal string.
                    if name == "median_ms":
                        np.testing.assert_allclose(value,row.median_ms,rtol=1e-14,atol=1e-12)
                    else:
                        assert value == getattr(row,name), (seed, row.arm, name)
                if command is None:
                    legacy = run(trace,pool["cut"],D,*low,*(high or (None,None)),switch_ms=threshold)
                    for name in ("state","time","bytes","backlog","high"):
                        np.testing.assert_array_equal(result[name],legacy[name])
                    local_legacy_checks += 1
                # Freeze this run's actual stage membership solely for an identity test.
                # This matched-trajectory check is never an online baseline.
                group = row.arm.split("_")[0]
                frozen = replay_mix(fn,trace,pool["cut"],D,blocks,group,result["staged"],command)
                for name in ("state","time","bytes","backlog","dispatches","polls","staged"):
                    np.testing.assert_array_equal(result[name],frozen[name])
                preassigned_equivalence_checks += 1

        # Verify independently preassigned nonconstant masks/timers against the
        # other archived V2 implementation, which lacks any initial dispatch charge.
        mixed_checks = 0
        for cohort in ("Real-IAD",):
            pool = load_pool(cohort)
            trace = make_trace(pool, 81874, 1100)
            blocks = prepare(trace,pool,orders,81874)
            preselected = np.arange(len(trace["arrival"])) % 7 < 3
            for group in ("fixed","greedy"):
                for D in (5,10,15,20):
                    m,t = blocks[group]
                    full_m,full_t = blocks["all"]
                    mask = np.where(preselected,m,full_m)
                    timer = np.where(preselected,t,full_t)
                    ref = run(trace,pool["cut"],D,mask,timer)
                    obs = replay_mix(fn,trace,pool["cut"],D,blocks,group,preselected)
                    for name in ("state","time","bytes","backlog","high"):
                        np.testing.assert_array_equal(obs[name],ref[name])
                    np.testing.assert_array_equal(obs["staged"],preselected)
                    mixed_checks += 1
    return {"kernel_sha256":kernel_hash,"v3_arm_seed_profile_rows_reproduced":len(original),
            "legacy_v2_local_event_array_comparisons":local_legacy_checks,
            "preassigned_branch_identity_runs":preassigned_equivalence_checks,
            "independent_mixed_group_checks":mixed_checks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2",type=Path,required=True)
    parser.add_argument("--v3",type=Path,required=True)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    result = validate(args.v2.resolve(),args.v3.resolve())
    output = json.dumps(result,indent=2) + "\n"
    if args.out:
        args.out.write_text(output)
    print(output,end="")
