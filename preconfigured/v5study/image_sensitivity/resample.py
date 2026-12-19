"""Stratified held-out image-pool bootstrap for the frozen primary V5 comparison."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"experiment"))
from run_experiment import (compile_engine, fit_orders, load_pool, make_trace, prepare,
                            replay, replay_mix, schedule, shared_marks)
from engine import run as reference_fifo

RATE = 1100
DEADLINE = 20
TRAFFIC_SEEDS = tuple(range(760000,760012))
IMAGE_SEED = 762400
BOOTSTRAPS = 400
WARMUP = 500
SCORED = 2000
COHORT = "Real-IAD"
COUNT_FIELDS = ("n","good","bad","good_releases","defect_releases","bytes","timeouts")
ENDPOINTS = ("cost_mix_minus_queue","yield_queue_minus_mix_pp","escape_queue_minus_mix_pp",
             "bytes_queue_minus_mix_per_part","timeout_queue_minus_mix_pp")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(trace,result):
    bad = trace["bad"][WARMUP:].astype(bool)
    state = result["state"][WARMUP:]
    release = state == 1
    return np.array([len(bad),(~bad).sum(),bad.sum(),(release & ~bad).sum(),
                     (release & bad).sum(),result["bytes"][WARMUP:].sum(),(state == 0).sum()],
                    dtype=np.int64)


def calculate(total):
    n,good,bad,gr,br,wire,timeouts = total.T
    y, e, b, t = gr/good, br/bad, wire/n, timeouts/n
    cost = (1-y) + 5*e + .1*b/265 + .25*t
    return np.array([cost[1]-cost[0],100*(y[0]-y[1]),100*(e[0]-e[1]),
                     b[0]-b[1],100*(t[0]-t[1])])


def experiment(frozen,out,workers):
    out.mkdir(parents=True,exist_ok=True)
    choices = pd.read_csv(frozen)
    row = choices.query("rate==@RATE and deadline==@DEADLINE").squeeze(axis=0)
    assert row.queue_arm == "greedy_free_30" and row.qualified
    pool = load_pool(COHORT, "test")
    assert len(np.unique(pool["ids"])) == len(pool["ids"]) == 3794
    orders = fit_orders(load_pool(COHORT,"fit"))
    strata = 2*pool["indices"] + pool["bad"].astype(np.int32)
    groups = tuple(np.flatnonzero(strata == s) for s in np.unique(strata))
    identity = np.arange(len(strata))
    pieces = []
    for seed in TRAFFIC_SEEDS:
        trace = make_trace(pool, seed, RATE, WARMUP+SCORED)
        blocks = prepare(trace,pool,orders,seed)
        stage = shared_marks(seed)[:WARMUP+SCORED] < row.mix_p
        mix = blocks[row.mix_group]
        first = (np.where(stage,mix[0],blocks["all"][0]),np.where(stage,mix[1],blocks["all"][1]))
        pieces.append((trace,schedule(row.queue_arm,blocks,DEADLINE),first))

    with TemporaryDirectory() as tmp:
        fn = compile_engine(tmp)
        def one(draw, verification=False):
            if draw == -1:
                index = identity
            else:
                # SeedSequence.spawn indices reproduce SeedSequence(seed,spawn_key=(draw,)).
                rng = np.random.default_rng(np.random.SeedSequence(IMAGE_SEED,spawn_key=(draw,)))
                index = np.empty_like(identity)
                for ids in groups:
                    index[ids] = rng.choice(ids,size=len(ids),replace=True)
                assert np.array_equal(strata,strata[index])
            counts = np.zeros((2,len(COUNT_FIELDS)),dtype=np.int64)
            for seed, (base,queue,mix) in zip(TRAFFIC_SEEDS,pieces):
                trace = dict(base)
                trace["scores"] = pool["scores"][index[trace["ids"]]]
                if verification:
                    # Explicitly create a remapped empirical pool and rerun the original
                    # workload sampler. Scores carry all five views of the drawn identity.
                    altered = {**pool,"scores":pool["scores"][index],"ids":pool["ids"][index]}
                    direct = make_trace(altered,seed,RATE,WARMUP+SCORED)
                    for field in ("scores","arrival","bad","runtime","uniform","masks","timers","indices"):
                        np.testing.assert_array_equal(direct[field],trace[field])
                live = replay(fn,trace,pool["cut"],DEADLINE,*queue)
                blind = replay(fn,trace,pool["cut"],DEADLINE,mix)
                if verification:
                    lo,hi,threshold = queue
                    for policy,got,low,high,sw in (("live",live,lo,hi,threshold),("open",blind,mix,None,0)):
                        check = reference_fifo(trace,pool["cut"],DEADLINE,*low,
                                               *(high or (None,None)),switch_ms=sw)
                        for name in ("state","time","bytes","backlog","high"):
                            np.testing.assert_array_equal(got[name],check[name],err_msg=policy)
                counts += np.stack((collect(trace,live),collect(trace,blind)))
            assert np.array_equal(counts[0,:3],counts[1,:3])
            return counts

        base = one(-1,verification=True)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            all_counts = np.stack(list(executor.map(one,range(BOOTSTRAPS))))
        for draw in (0,199,399):
            np.testing.assert_array_equal(all_counts[draw],one(draw,verification=True))

    assert np.all(all_counts[:,:,:3] == base[None,:,:3])
    effects = np.stack([calculate(c) for c in all_counts])
    limits = np.quantile(effects,[.025,.975],axis=0)
    central = calculate(base)
    raw = pd.DataFrame(effects,columns=ENDPOINTS)
    raw.insert(0,'draw',np.arange(BOOTSTRAPS))
    long = np.concatenate((base[None],all_counts))
    raw = pd.concat([pd.DataFrame([dict(draw=-1,**dict(zip(ENDPOINTS,central)))]),raw],ignore_index=True)
    for j,arm in enumerate(("queue","mix")):
        for k,name in enumerate(COUNT_FIELDS):
            raw[f"{arm}_{name}"] = long[:,j,k]
    raw.to_csv(out/"image_replicates.csv", index=False, float_format="%.12g")
    summary = pd.DataFrame(dict(endpoint=ENDPOINTS,original=central,lo_025=limits[0],hi_975=limits[1]))
    summary.to_csv(out/"image_intervals.csv",index=False,float_format="%.12g")
    info = dict(cohort=COHORT,rate=RATE,deadline_ms=DEADLINE,local_starts=True,
                live=row.queue_arm,group=row.mix_group,stage_probability=row.mix_p,
                frozen_choices_sha256=sha(frozen),image_draws=BOOTSTRAPS,image_seed=IMAGE_SEED,
                image_spawn_keys="(draw index,) for draw index 0 through 399",
                traffic_seeds=TRAFFIC_SEEDS,warmup_per_path=WARMUP,scored_per_path=SCORED,
                evaluated_parts_per_replicate=int(base[0,0]),good=int(base[0,1]),defective=int(base[0,2]),
                pool_parts=len(identity),number_product_label_strata=len(groups),
                scores_and_path_inputs_checked_at_draws=[-1,0,199,399],
                archived_legacy_fifo_trajectories_checked=(1+3)*2*len(TRAFFIC_SEEDS))
    (out/"image_audit.json").write_text(json.dumps(info,indent=2)+"\n")
    print(summary.to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frozen",type=Path,default=HERE.parent/"experiment/results/frozen_choices.csv")
    ap.add_argument("--out",type=Path,default=HERE/"results")
    ap.add_argument("--workers",type=int,default=min(4,len(os.sched_getaffinity(0))))
    args=ap.parse_args()
    if args.workers < 1:
        ap.error("Use at least one worker")
    experiment(args.frozen,args.out,args.workers)
