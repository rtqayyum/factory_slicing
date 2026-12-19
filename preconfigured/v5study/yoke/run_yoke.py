"""Swap entire first-group schedules between independent pairs of primary test streams."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sim"))
from v5sim import compile_engine, replay, replay_mix, schedule

N, WARMUP = 3_500, 500
SEEDS = range(740_000, 740_040)
RATE, DEADLINE, ARM = 1_100, 20, "greedy_free_30"
COUNTS = ["n", "good", "bad", "gr", "br", "to", "nbytes", "staged"]
NAMES = ["yield_pct", "escape_pct", "bytes_per_part", "timeout_pct", "normalized_cost", "stage_pct"]


def endpoints(array):
    n, good, bad, gr, br, to, nbytes, staged = np.moveaxis(array, -1, 0)
    y, e, b, q = gr / good, br / bad, nbytes / n, to / n
    return np.stack([100*y, 100*e, b, 100*q, 1-y+5*e+0.10*b/265+0.25*q, 100*staged/n], axis=-1)


def contrast(seed_data):
    roles = [seed_data[seed_data.role == role].sort_values("seed") for role in ("live", "donor")]
    for arm in roles:
        np.testing.assert_array_equal(arm.seed, SEEDS)
    arrays = [arm[COUNTS].to_numpy().reshape(len(SEEDS) // 2, 2, len(COUNTS)).sum(axis=1) for arm in roles]
    # Both members of a dyad reuse each other's branch schedules. Keep the whole dyad together.
    weights = np.random.default_rng(8182071).multinomial(20, np.full(20, 1/20), size=10_000)
    weights = np.vstack([np.ones((1, 20), dtype=int), weights])
    live, donor = (endpoints(weights @ a) for a in arrays)
    diff = donor-live
    bounds = np.quantile(diff[1:], [0.025, 0.975], axis=0)
    return pd.DataFrame({"metric":NAMES, "live":live[0], "donor":donor[0],
                         "donor_minus_live":diff[0], "dyad_ci_low":bounds[0], "dyad_ci_high":bounds[1]})


def run(v2, out):
    sys.path[:0] = [str(v2/"primary"), str(v2/"research")]
    from engine import load_pool, make_trace
    from study import fit_orders, load_rules, metrics, prepare

    assert load_rules()[("Real-IAD", RATE, DEADLINE)] == ARM
    fit = fit_orders(load_pool("Real-IAD", "fit"))
    pool = load_pool("Real-IAD", "test")
    assert pool["cut"] == 615
    seed_rows, branch_rows = [], []
    with TemporaryDirectory() as tmp:
        fn = compile_engine(tmp)
        for first in SEEDS[::2]:
            pair = (first, first + 1)
            streams = {}
            for seed in pair:
                trace = make_trace(pool, seed, RATE, n=N)
                blocks = prepare(trace, pool, fit, seed)
                low, high, threshold = schedule(ARM, blocks, DEADLINE)
                live = replay(fn, trace, pool["cut"], DEADLINE, low, high, threshold)
                assert np.array_equal(live["staged"], live["backlog"] < 6.)
                streams[seed] = (trace, blocks, live)
            for target, donor in (pair, pair[::-1]):
                trace, blocks, live = streams[target]
                stage = streams[donor][2]["staged"].copy()
                self_replay = replay_mix(fn, trace, pool["cut"], DEADLINE, blocks, "greedy", live["staged"])
                for field in ("state", "time", "bytes", "backlog", "polls", "staged"):
                    np.testing.assert_array_equal(self_replay[field], live[field])
                swapped = replay_mix(fn, trace, pool["cut"], DEADLINE, blocks, "greedy", stage)
                np.testing.assert_array_equal(swapped["staged"], stage)
                difference = stage != live["staged"]
                branch_rows.append({"target_seed":target,"donor_seed":donor, "scored_disagreements":int(difference[WARMUP:].sum()),
                    "warmup_disagreements":int(difference[:WARMUP].sum()),
                    "live_branch_vector_hex_little":np.packbits(live["staged"],bitorder="little").tobytes().hex()})
                for role, result in (("live", live), ("donor", swapped)):
                    mask = result["staged"]
                    seed_rows.append(dict(seed=target, donor_seed=donor, role=role,
                                          **metrics(trace,result,drop=WARMUP),
                                          staged=int(mask[WARMUP:].sum()),
                                          warmup_staged=int(mask[:WARMUP].sum()),
                                          scored_transitions=int(np.count_nonzero(np.diff(mask[WARMUP:])))))
    out.mkdir(parents=True,exist_ok=True)
    rows = pd.DataFrame(seed_rows)
    for field in ("good","bad"):
        by_arm = rows.pivot(index="seed",columns="role",values=field)
        assert (by_arm["donor"] == by_arm["live"]).all()
    for field in ("staged","warmup_staged","scored_transitions"):
        dyad_sum = rows.groupby([rows.seed//2,"role"])[field].sum().unstack()
        assert (dyad_sum["live"] == dyad_sum["donor"]).all()
    rows.drop(columns="high").to_csv(out/"yoke_seed_counts.csv",index=False)
    pd.DataFrame(branch_rows).to_csv(out/"branch_sequences.csv.gz",index=False,
                                     compression={"method":"gzip","mtime":0})
    effect = contrast(rows)
    effect.to_csv(out/"yoke_contrasts.csv",index=False)
    print(effect.to_string(index=False))
    print("Scored branch mismatches:",sum(row["scored_disagreements"] for row in branch_rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2",type=Path,required=True,help="Extracted V2 source with primary/ and research/")
    parser.add_argument("--out",type=Path,default=HERE/"results")
    args = parser.parse_args()
    run(args.v2.resolve(),args.out)
