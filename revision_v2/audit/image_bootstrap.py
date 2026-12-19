"""Resample distinct benchmark identities, rerun the same paired queue workloads."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "research"))
from engine import load_pool, make_trace, run

CONDITIONS = [(900, 10), (1100, 20)]
METRICS = ["good_yield_pp", "defect_escape_pp", "bytes_per_part"]
TRAFFIC_SEED = 42137
IMAGE_SEED = 60381


def compare(pool, traces, index_map, deadline, warm, denominators):
    total = np.zeros(3)
    for trace in traces:
        trace = dict(trace)
        trace["scores"] = pool["scores"][index_map[trace["ids"]]]
        refs = run(trace, pool["cut"], deadline, 31, 0)
        staged = run(trace, pool["cut"], deadline, trace["masks"], trace["timers"])
        diff = (staged["state"][warm:] == 1).astype(int) - (refs["state"][warm:] == 1)
        bad = trace["bad"][warm:].astype(bool)
        total += [diff[~bad].sum(), diff[bad].sum(),
                  (staged["bytes"][warm:] - refs["bytes"][warm:]).sum()]
    return total / denominators * [100, 100, 1]


def experiment(cohort, bootstrap, inner_seeds, size, warm, workers):
    pool = load_pool(cohort, "test", "boost")
    codes = 2 * pool["indices"] + pool["bad"].astype(int)
    groups = [np.flatnonzero(codes == code) for code in np.unique(codes)]
    index = np.arange(len(codes))
    assert len(np.unique(pool["ids"])) == len(index)
    balances = {}
    experiments = {}
    for rate, deadline in CONDITIONS:
        traces = [make_trace(pool, TRAFFIC_SEED + j, rate, size + warm)
                  for j in range(inner_seeds)]
        bad = sum(int(tr["bad"][warm:].sum()) for tr in traces)
        balances[(rate,deadline)] = np.array([size*inner_seeds - bad, bad, size*inner_seeds])
        experiments[(rate,deadline)] = traces
    def run_one(seed):
        if seed is None:
            index_map = index
        else:
            rng = np.random.default_rng(seed)
            index_map = np.empty_like(index)
            for ids in groups:
                index_map[ids] = rng.choice(ids, size=len(ids), replace=True)
            assert np.array_equal(codes, codes[index_map])
        return np.asarray([compare(pool, traces, index_map, deadline, warm,
                                   balances[(rate,deadline)])
                           for (rate,deadline),traces in experiments.items()])
    original = run_one(None)
    seeds = np.random.SeedSequence(IMAGE_SEED + (cohort=="Real-IAD")).spawn(bootstrap)
    with ThreadPoolExecutor(max_workers=workers) as threads:
        sampled = np.stack(list(threads.map(run_one, seeds)))
    quant = np.quantile(sampled, [0.025,0.975], axis=0)
    records = []
    for k,(rate,d) in enumerate(CONDITIONS):
        good,bad,n = balances[(rate,d)]
        for j,metric in enumerate(METRICS):
            records.append(dict(cohort=cohort, rate=rate, deadline_ms=d, metric=metric,
                original=original[k,j], lo_025=quant[0,k,j], hi_975=quant[1,k,j],
                image_draws=bootstrap, traffic_seeds=inner_seeds, warmup_per_seed=warm,
                scored_per_seed=size, good_presentations=int(good), defective_presentations=int(bad),
                distinct_test_ids=len(index), product_label_strata=len(groups)))
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image-draws", type=int, default=500)
    ap.add_argument("--traffic-seeds", type=int, default=12)
    ap.add_argument("--scored", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=350)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--output", type=Path, default=HERE / "image_intervals.csv")
    args = ap.parse_args()
    if min(args.image_draws, args.traffic_seeds, args.scored, args.workers) < 1 or args.warmup < 0:
        ap.error("Draw, seed, presentation and worker counts must be positive; warm-up must be nonnegative.")
    records=[]
    for cohort in ["MANTA", "Real-IAD"]:
        records.extend(experiment(cohort, args.image_draws, args.traffic_seeds,
            args.scored, args.warmup, args.workers))
    results=pd.DataFrame(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False, float_format="%.8f")
    print(results[["cohort","rate","deadline_ms","metric","original","lo_025","hi_975"]].to_string(index=False))

if __name__ == "__main__":
    main()
