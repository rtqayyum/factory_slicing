"""Paired FIFO replays on disjoint parameter grids and independent traffic seeds."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from ctypes import CDLL, c_int, c_double
from itertools import product
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd
from numpy.ctypeslib import ndpointer
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE.parents[1] / "input/study/inspection_project"
READ_OPTIONS = dict(usecols=["idx", "camera", "stage", "split", "bad", "boost", "product"])
KEYS = ["cohort", "capacity_mbps", "rate_parts_s", "deadline_ms", "poll_bytes"]
ARM = ["eager", "staged", "online_queue"]
COUNTS = ["good_n", "bad_n", "good_pass", "bad_pass", "bytes_sent", "reports_requested",
          "reports_sent", "polls_issued", "polls_sent", "parts_staged", "full_good_pass", "full_bad_pass"]
WARM, COUNT = 300, 1500
GRID = {
    "development": ([1.25, 2, 3, 4.5], [400, 800, 1200, 1700], [8,32,64], range(630100,630108)),
    "test": ([1.5,2.5,4], [600,1000,1500], [16,48], range(910200,910224)),
}

def score_pool(df):
    five = df.pivot(index="idx", columns="camera", values="boost").sort_index()
    parts = df.drop_duplicates("idx").set_index("idx").loc[five.index]
    assert five.shape[1] == 5 and five.notna().all().all()
    return np.ascontiguousarray(np.rint(five.to_numpy()*255), dtype="int32"), parts

def source(root, stage, out):
    base = root / "review_inputs/inspection_study"
    data, metadata = {}, []
    for cohort, folder in [("MANTA",base/"results"), ("Real-IAD",base/"realiad/results")]:
        raw = pd.read_csv(folder/"predictions.csv.gz", **READ_OPTIONS).query("split=='random'")
        scores, parts = score_pool(raw[raw.stage.eq(stage)])
        qc, cp = score_pool(raw[raw.stage.eq("cal")])
        cdef = np.sort(qc[cp.bad.astype(bool)].sum(axis=1))
        ranks = np.flatnonzero(binom.cdf(np.arange(len(cdef)),len(cdef),.01) <= .05)
        cutoff = int(cdef[ranks[-1]]) if len(ranks) else 0
        assert cutoff == {"MANTA":4,"Real-IAD":20}[cohort]
        group = pd.read_csv(folder/"schedules.csv").query("split=='random'").set_index("product")
        clocks = pd.read_csv(folder/"runtime.csv.gz")
        profiles = {p: np.array([rows.loc[rows.camera.eq(v),"ms"].to_numpy()[:16] for v in range(5)]) for p,rows in clocks.groupby("product")}
        assert all(r.shape==(5,16) for r in profiles.values())
        groups = group.loc[parts["product"]]
        mask = groups.timer_mask.to_numpy("int32")
        timer = groups.timer_fraction.to_numpy("float64")
        names = parts["product"].to_numpy()
        data[cohort] = (scores,parts.bad.to_numpy("uint8"),names,profiles,mask,timer,cutoff)
        if stage == "design":
            picked = ((mask[:,None] >> np.arange(5)) & 1).astype(bool)
            remaining = 5-picked.sum(axis=1)
            partial = (scores*picked).sum(axis=1)
            ambiguous = (partial<cutoff) & ((partial+255*remaining)>=cutoff)
            metadata.append(dict(cohort=cohort, design_n=len(scores), cutoff=cutoff,
                                 first_wave_mean_views=picked.sum(axis=1).mean(),
                                 mean_followup_views_no_loss=(remaining*ambiguous).mean(),
                                 ambiguity_rate_no_loss=ambiguous.mean(),
                                 fraction_feedback_timer=(timer<0).mean(),
                                 median_per_view_ms=np.median(np.concatenate(list(profiles.values())))))
    if metadata: pd.DataFrame(metadata).to_csv(out/"design_cohort_profiles.csv",index=False)
    return data

def library(path):
    subprocess.run(["g++","-std=c++17","-O3","-shared","-fPIC",str(HERE/"replay.cpp"),"-o",str(path)], check=True)
    lib = CDLL(str(path)); f = lib.replay
    def ptr(dtype): return ndpointer(dtype=dtype,flags="C_CONTIGUOUS")
    f.argtypes = [c_int,c_double,c_double,c_int,c_int,c_int,ptr("float64"),ptr("int32"),ptr("float64"),ptr("uint8"),
                  ptr("int32"),ptr("float64"),ptr("int32")]
    f.restype = c_int
    return f

def draws(params, seed, kind):
    scores,bad,names,profiles,mask,timer,cutoff = params
    streams = np.random.SeedSequence(seed).spawn(5)
    ids = np.random.default_rng(streams[0]).integers(len(scores), size=COUNT)
    gaps = np.random.default_rng(streams[1]).exponential(size=COUNT)
    success = np.ascontiguousarray(np.random.default_rng(streams[2]).random((COUNT,5)) >= .02,dtype="uint8")
    cpu_idx = np.random.default_rng(streams[3]).integers(0,16,size=(COUNT,5))
    rt = np.empty((COUNT,5))
    products = names[ids]
    for p in np.unique(products):
        subset = products==p
        rt[subset] = profiles[p][np.arange(5),cpu_idx[subset]]
    if kind=="bursty":
        mod = np.random.default_rng(streams[4])
        first = int(mod.integers(2))
        state = np.r_[first,(first + np.cumsum(mod.random(COUNT-1)<.125))%2]
        gaps *= np.where(state==0,.25,1.75)
    return np.cumsum(gaps), scores[ids], rt, success, mask[ids], timer[ids], bad[ids][WARM:], cutoff

def run_group(key, data, mode, kind, replay):
    cohort,seed = key
    capacities,rates,polls,_ = GRID[mode]
    times,q,rt,succ,mask,timer,bad,threshold = draws(data[cohort],seed,kind)
    rows = []
    for cap, rate, d in product(capacities,rates,(5,10,15,20)):
        arrivals = times*(1000/rate)
        eager = None
        for poll in polls:
            for pi,arm in enumerate(ARM):
                if pi==0 and eager is not None:
                    values=eager
                else:
                    result = np.zeros((COUNT,7),dtype="int32")
                    flag = replay(COUNT,d,cap,poll,threshold,pi,arrivals,q,rt,succ,mask,timer,result)
                    if flag: raise AssertionError("Authorization or report accounting violation")
                    record=result[WARM:]
                    passed,full,staged,requests,issued,admitted,sent = record.T
                    good = bad==0
                    values = (good.sum(),bad.sum(),passed[good].sum(),passed[~good].sum(),
                              53*sent.sum()+poll*admitted.sum(),requests.sum(),sent.sum(),
                              issued.sum(),admitted.sum(),staged.sum(),full[good].sum(),full[~good].sum())
                    if pi==0: eager=values
                rows.append([cohort,cap,rate,d,poll,seed,kind,arm,*values])
    return rows

def summarize(df):
    counts = df.groupby(KEYS+["policy"])[COUNTS].sum().reset_index()
    counts["good_pct"] = 100*counts.good_pass/counts.good_n
    counts["bad_pct"] = 100*counts.bad_pass/counts.bad_n
    wide=counts.pivot(index=KEYS,columns="policy",values=["good_pct","bad_pct"])
    wide.columns=[f"{arm}_{outcome}" for outcome,arm in wide.columns]
    passages=(100*df.good_pass/df.good_n).groupby([*(df[x] for x in KEYS),df.seed,df.policy]).first().unstack()
    wide["delta_pp"]=(passages.staged-passages.eager).groupby(level=KEYS).mean()
    return wide.reset_index()

def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["development","test","bursty"])
    p.add_argument("--root",type=Path,default=DEFAULT_INPUT)
    p.add_argument("--out",type=Path,default=HERE)
    p.add_argument("--workers",type=int,default=6)
    args=p.parse_args()
    mode="development" if args.mode=="development" else "test"
    kind="bursty" if args.mode=="bursty" else "poisson"
    args.out.mkdir(parents=True,exist_ok=True)
    data=source(args.root,"design" if mode=="development" else "test",args.out)
    keys=list(product(data,GRID[mode][-1]))
    with tempfile.TemporaryDirectory() as tmp:
        replay=library(Path(tmp)/"queue.so")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            rows=[row for batch in pool.map(lambda k:run_group(k,data,mode,kind,replay),keys) for row in batch]
    df=pd.DataFrame(rows,columns=KEYS+["seed","traffic_kind","policy",*COUNTS])
    assert df[KEYS+["seed","policy"]].duplicated().sum()==0
    assert ((df.good_n+df.bad_n)==1200).all()
    assert (df.good_pass<=df.full_good_pass).all() and (df.bad_pass<=df.full_bad_pass).all()
    assert df[df.policy.eq("eager")].parts_staged.eq(0).all()
    assert df[df.policy.eq("staged")].parts_staged.eq(1200).all()
    df.to_csv(args.out/f"{args.mode}_episodes.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    summary=summarize(df)
    summary.to_csv(args.out/f"{args.mode}_cells.csv",index=False)
    print(args.mode,len(df),"rows",len(summary),"cells",flush=True)

if __name__=="__main__": main()
