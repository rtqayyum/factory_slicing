"""Freeze report choices on earlier timestamps and replay both arms on a later shift.

Each input chronology is supplied separately. The only measured inputs from the line
are observation IDs, shift IDs and timestamps. Five-view part truth and scores are
independently assigned from an archived dataset.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
PROJECT = BASE.parents[1]
sys.path.insert(0, str(PROJECT / "crossover/engine"))
import run as archived

BUDGETS = [5, 10, 15, 20]
CAPACITY = 2.0
POLL = 32
N_PERM = 99
DESIGN_SEEDS = list(range(420130, 420146))
TEST_SEEDS = list(range(520130, 520154))
COHORTS = ["MANTA", "Real-IAD"]
RAW_COLS = ["good_n", "defective_n", "good_pass", "defective_pass", "bytes", "requests", "reports", "polls"]


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def chronology(path):
    frame = pd.read_csv(path, dtype={"record_id":str, "shift_id":str, "timestamp_ns":"int64"})
    required = ["record_id","shift_id","timestamp_ns"]
    if not set(required) <= set(frame) or frame[required].isna().any().any():
        raise ValueError("Input requires complete record_id, shift_id, timestamp_ns")
    if frame.record_id.duplicated().any() or not frame.timestamp_ns.is_monotonic_increasing:
        raise ValueError("Need unique record IDs in chronological source order")
    groups = []
    for name,g in frame.groupby("shift_id",sort=False):
        times = g.timestamp_ns.to_numpy(dtype=np.int64)
        if len(times)>1 and times[-1]<=times[0]:
            raise ValueError("Multiple records in an included shift need at least two distinct timestamps")
        if groups and times[0] <= groups[-1][1][-1]:
            raise ValueError("Shifts overlap or are out of order")
        groups.append((name,times))
    if not groups:
        raise ValueError("No shifts")
    return groups


def sequence_summary(shift,times):
    gaps=np.diff(times)/1e6
    lag1=np.corrcoef(gaps[:-1],gaps[1:])[0,1] if len(gaps)>=3 and gaps[:-1].std()>0 and gaps[1:].std()>0 else None
    return dict(shift_id=shift,parts=len(times),first_ns=int(times[0]),last_ns=int(times[-1]),
                span_s=(times[-1]-times[0])/1e9,observed_rate_per_s=((len(times)-1)*1e9/(times[-1]-times[0]) if len(gaps) else None),
                min_gap_ms=gaps.min() if len(gaps) else None,median_gap_ms=np.median(gaps) if len(gaps) else None,max_gap_ms=gaps.max() if len(gaps) else None,
                gap_cv=gaps.std(ddof=1)/gaps.mean() if len(gaps)>1 else None,
                gap_lag1=lag1,ties=int((gaps==0).sum()),gaps_less_than_20ms=int((gaps<20).sum()))


def marks(params,n,seed,shift,ci):
    # Hash the shift ID to avoid Python process-dependent salted hash values.
    label_id=int(sha256(shift.encode()).hexdigest()[:8],16)
    streams=np.random.SeedSequence([seed,label_id,ci]).spawn(3)
    scores,bad,products,clocks,masks,timer,cutoff=params
    ids=np.random.default_rng(streams[0]).integers(len(scores),size=n)
    success=np.ascontiguousarray(np.random.default_rng(streams[1]).random((n,5))>=.02,dtype='uint8')
    draws=np.random.default_rng(streams[2]).integers(0,16,(n,5))
    rt=np.empty((n,5))
    for product in np.unique(products[ids]):
        ix=products[ids]==product
        rt[ix]=clocks[product][np.arange(5),draws[ix]]
    return scores[ids],rt,success,masks[ids],timer[ids],cutoff,bad[ids].astype(bool)


def simulate(library, offsets, sample, budget, policy):
    q,clock,success,mask,timer,cutoff,bad=sample
    n=len(offsets)
    result=np.zeros((n,7),dtype="int32")
    if library(n,budget,CAPACITY,POLL,cutoff,policy,offsets,q,clock,success,mask,timer,result):
        raise ValueError("Authorization or service accounting invariant failed")
    passed,full,_,requests,issued,polls,sent=result.T
    assert (passed<=full).all()
    return list(map(int,[(~bad).sum(),bad.sum(),passed[~bad].sum(),passed[bad].sum(),
                         53*sent.sum()+POLL*polls.sum(),requests.sum(),sent.sum(),polls.sum()]))


def perm_offsets(gaps, shuffle, shift):
    if shuffle:
        si=int(sha256(shift.encode()).hexdigest()[:8],16)
        gaps=np.random.default_rng(np.random.SeedSequence([620130,si,shuffle])).permutation(gaps)
    return np.ascontiguousarray(np.r_[0,np.cumsum(gaps,dtype="int64")]/1e6)


def settings():
    return dict(deadlines_ms=BUDGETS,capacity_mbps=CAPACITY,poll_bytes=POLL,score_bytes=53,
                reply_loss=0.02,fixed_reply_ms=1,design_seeds=DESIGN_SEEDS,evaluation_seeds=TEST_SEEDS,
                n_permutations=N_PERM,sampling="distinct synthetic mark draws from design/test capture pools",
                primary_deadline_ms=10,choice="higher equal-weighted earlier-shift mean intact yield, eager on tie")


def replay(path,archive,out,evaluation,freeze=None):
    out.mkdir(exist_ok=True,parents=True)
    rows=[]
    metadata=[]
    groups=chronology(path)
    if evaluation:
        lock=json.loads(freeze.read_text())
        assert lock["settings"]==settings() and lock["script_sha256"]==digest(__file__)
        assert lock["engine_sha256"]==digest(Path(archived.__file__).with_name("replay.cpp"))
        assert lock["input_reader_sha256"]==digest(archived.__file__)
        if len(groups)!=1 or groups[0][1][0]<=lock["last_development_ns"]:
            raise ValueError("Single test shift must follow all included design timestamps")
        assert groups[0][0] not in lock["earlier_shifts"]
    stage="test" if evaluation else "design"
    pool=archived.source(archive,stage,out)
    seeds=TEST_SEEDS if evaluation else DESIGN_SEEDS
    with TemporaryDirectory() as temp:
        lib=archived.library(Path(temp)/"queue.so")
        for shift,times in groups:
            gaps=np.diff(times)
            md=sequence_summary(shift,times)
            metadata.append(md)
            original=perm_offsets(gaps,0,shift)
            for ci,cohort in enumerate(COHORTS):
                all_samples=[marks(pool[cohort],len(times),k,shift,ci) for k in seeds]
                for budget in BUDGETS:
                    isolated=not len(gaps) or (gaps.min()>=budget*1000000)
                    n_shuffle=N_PERM if evaluation else 0
                    original_stats={}
                    for sh in range(n_shuffle+1):
                        offsets=original if sh==0 else perm_offsets(gaps,sh,shift)
                        assert offsets[-1]==original[-1]
                        for seed,item in zip(seeds,all_samples):
                            for pi,policy in enumerate(["eager","staged"]):
                                values=simulate(lib,offsets,item,budget,pi)
                                if isolated and sh and values!=original_stats[seed,pi]:
                                    raise ValueError("Physically isolated modeled parts unexpectedly interfere")
                                if sh==0: original_stats[seed,pi]=values
                                rows.append([shift,cohort,budget,seed,sh,policy,isolated,*values])
    r=pd.DataFrame(rows,columns=["shift_id","cohort","deadline_ms","seed","permutation","policy","isolated",*RAW_COLS])
    r.to_csv(out/f"{stage}_counts.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(metadata).to_csv(out/f"{stage}_trace.csv",index=False)
    if not evaluation:
        s=r.groupby(["shift_id","cohort","deadline_ms","policy"],sort=False)[["good_pass","good_n"]].sum()
        y=(100*s.good_pass/s.good_n).groupby(["cohort","deadline_ms","policy"]).mean().unstack()
        choices={}
        for (cohort,budget),p in y.iterrows():
            choices.setdefault(cohort,{})[str(budget)]="staged" if p.staged>p.eager else "eager"
        y.to_csv(out/"development_yields.csv")
        raw_paths=[archive/"review_inputs/inspection_study"/part/file for part in ["results","realiad/results"]
                   for file in ["predictions.csv.gz","runtime.csv.gz","schedules.csv"]]
        lock=dict(settings=settings(),choices=choices,first_development_ns=int(groups[0][1][0]),
                  last_development_ns=int(groups[-1][1][-1]),earlier_shifts=[x[0] for x in groups],
                  development_input_sha256=digest(path),development_results_sha256=digest(out/"development_yields.csv"),
                  script_sha256=digest(__file__),input_reader_sha256=digest(archived.__file__),
                  engine_sha256=digest(Path(archived.__file__).with_name("replay.cpp")),
                  archived_inputs_sha256={str(p.relative_to(archive)):digest(p) for p in raw_paths})
        (out/"freeze.json").write_text(json.dumps(lock,indent=2)+"\n")
        print("Development freeze",digest(out/"freeze.json"),choices)
    else:
        for rel,value in lock["archived_inputs_sha256"].items(): assert digest(archive/rel)==value
        summarize(r,lock,out)
        print("Evaluation complete",len(r),"rows; lock",digest(freeze))


def summarize(r,lock,out):
    summary=[]; contrasts=[]; permutation_audit=[]
    for (cohort,budget),g in r.groupby(["cohort","deadline_ms"]):
        selected=lock["choices"][cohort][str(budget)]
        g=pd.concat([g,g[g.policy.eq(selected)].assign(policy="frozen")])
        # Give each complete permutation equal weight within a seed. Pooled rate over
        # donor draws conditions on the realized total number of good/defective marks.
        for key,grp in g.groupby(["permutation","policy"]):
            sh,policy=key; t=grp[RAW_COLS].sum(); n=t.good_n+t.defective_n
            summary.append(dict(cohort=cohort,deadline_ms=budget,permutation=sh,policy=policy,selection=selected,
                                **t.to_dict(),yield_pct=100*t.good_pass/t.good_n,escape_pct=100*t.defective_pass/t.defective_n,
                                bytes_per_part=t.bytes/n))
        a=g[g.policy.ne("frozen")].groupby(["permutation","policy"])[["good_n","good_pass"]].sum()
        y=(100*a.good_pass/a.good_n).unstack()
        dif=y.staged-y.eager
        observed=dif.loc[0]; randomized=dif.drop(index=0)
        is_isolated=bool(g.isolated.all())
        # Lower tail probes whether original chronological order penalizes staged
        # more than randomly reshuffled gap orders, under exchangeability.
        permutation_p=(1+int((randomized<=observed+1e-12).sum()))/(1+len(randomized))
        permutation_audit.append(dict(cohort=cohort,deadline_ms=budget,original_delta_pp=observed,
            mean_shuffled_delta_pp=randomized.mean(),original_minus_shuffled_pp=observed-randomized.mean(),
            shuffled_q025_pp=randomized.quantile(.025),shuffled_q975_pp=randomized.quantile(.975),
            lower_tail_randomization_p=permutation_p,shuffles_executed=len(randomized),
            exact_invariance_from_gap_floor=is_isolated))
        # Conditional traffic-mark uncertainty only; a shift is a single real timing trajectory.
        by_seed=g[g.policy.ne("frozen")].copy()
        p=by_seed.pivot(index=["seed","permutation"],columns="policy",values="good_pass")
        good=by_seed[by_seed.policy.eq("eager")].set_index(["seed","permutation"]).good_n
        d=(p.staged-p.eager).unstack().sort_index()
        den=good.unstack().sort_index().iloc[:,0].to_numpy()
        numerator=d[0].to_numpy(); perm_mean=d.drop(columns=0).mean(axis=1).to_numpy()
        draws=np.random.default_rng(723411).integers(len(den),size=(10000,len(den)))
        for n,value in [("staged_minus_eager_original",numerator),("staged_minus_eager_shuffled",perm_mean),
                        ("order_effect",numerator-perm_mean)]:
            ratios=(value[draws].sum(axis=1)/den[draws].sum(axis=1))*100
            lo,hi=np.quantile(ratios,[.025,.975])
            contrasts.append(dict(cohort=cohort,deadline_ms=budget,contrast=n,
                                   pp=100*value.sum()/den.sum(),lower95_pp=lo,upper95_pp=hi))
    pd.DataFrame(summary).to_csv(out/"test_summary.csv",index=False)
    pd.DataFrame(permutation_audit).to_csv(out/"order_comparison.csv",index=False)
    pd.DataFrame(contrasts).to_csv(out/"paired_intervals.csv",index=False)


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("phase",choices=["freeze","evaluate"])
    ap.add_argument("csv",type=Path,help="Separate earlier or later chronology only")
    ap.add_argument("--archive",type=Path,default=PROJECT/"input/study/inspection_project")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--freeze",type=Path)
    args=ap.parse_args()
    if args.phase=="evaluate" and not args.freeze: ap.error("Evaluation requires --freeze")
    replay(args.csv,args.archive,args.out,args.phase=="evaluate",args.freeze)
