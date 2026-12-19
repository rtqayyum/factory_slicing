"""Paired analysis of the frozen Real-IAD open-loop comparison."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


BOOTSTRAP_SEED = 9051941
DRAWS = 10_000
SEEDS = list(range(740000, 740040))
RATES = (250, 900, 1100)
DEADLINES = (5, 10, 15, 20)
COUNT_COLUMNS = ["n","good","bad","gr","br","to","nbytes","staged","dispatches","polls"]
METRIC_NAMES = ["yield_pct","escape_pct","bytes_per_part","timeout_pct","stage_pct","cost"]
INDEX = ["rate","deadline","role","command_bytes"]
PRIMARY = (1100,20)
ROLES = ("queue","mix","matched","all")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pooled(counts):
    n, good, bad, gr, br, timeout, byte_count, staged, _, _ = counts.T
    if (good == 0).any() or (bad == 0).any() or (n == 0).any():
        raise ValueError("Zero metric denominator encountered.")
    y = gr/good
    e = br/bad
    q = timeout/n
    b = byte_count/n
    j = (1-y) + 5*e + .1*b/265 + .25*q
    return np.column_stack((100*y, 100*e, b, 100*q, 100*staged/n, j))


def load_inputs(folder):
    count_file = folder/"test_seeds.csv.gz"
    design_file = folder/"frozen_choices.csv"
    df = pd.read_csv(count_file)
    choices = pd.read_csv(design_file).set_index(["rate","deadline"]).sort_index()
    cells = {(r,d) for r in RATES for d in DEADLINES}
    if set(choices.index) != cells or not choices.index.is_unique:
        raise ValueError("Frozen choices do not cover every expected condition once.")
    if df.duplicated(INDEX+["seed"]).any():
        raise ValueError("Duplicate arm/condition/seed record.")
    x = df[COUNT_COLUMNS].to_numpy()
    if not np.isfinite(x).all() or not np.equal(x,np.floor(x)).all() or np.any(x<0):
        raise ValueError("Invalid count record.")
    if not ((df.n==3000)&(df.good+df.bad==df.n)&(df.gr<=df.good)&(df.br<=df.bad)&
            (df.gr+df.br+df.to<=df.n)&(df.staged<=df.n)&(df.dispatches<=df.n)&(df.polls<=df.n)).all():
        raise ValueError("Counts violate arrival or outcome invariants.")
    common = df.groupby(["rate","deadline","seed"])[["n","good","bad"]].nunique()
    if not (common==1).all().all():
        raise ValueError("Unpaired enrolled or label counts.")
    pieces = {}
    for key, g in df.groupby(INDEX):
        g = g.sort_values("seed")
        if g.seed.tolist() != SEEDS:
            raise ValueError(f"Wrong or missing traffic seed in {key}.")
        r,d,role,size=key
        if role not in ROLES or size not in (0,8,32) or not (g.path_ms == (.25 if size else 0.)).all():
            raise ValueError(f"Invalid path or arm {key}.")
        pieces[key] = g[COUNT_COLUMNS].to_numpy(dtype='int64')
    expected_local={(r,d,role,0) for r,d in cells for role in ROLES}
    expected_remote={(1100,d,role,size) for d in (10,20) for role in ('queue','mix','matched') for size in (8,32)}
    if not expected_local|expected_remote <= pieces.keys():
        raise ValueError("One or more prespecified conditions are missing.")
    return choices, pieces


def margin_verdict(floor,cap,yield_pct,escape_pct):
    if floor > 1 or cap > 1:
        raise ValueError("Operating limits must be fractions.")
    y = yield_pct >= 100*floor
    e = escape_pct <= 100*cap
    if y and e:
        return "both"
    if y:
        return "escape_exceeded"
    if e:
        return "yield_shortfall"
    return "both_missed"


def bootstrap(folder,out):
    choices, pieces = load_inputs(folder)
    out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(BOOTSTRAP_SEED)
    sampled_indices=rng.integers(0,len(SEEDS),size=(DRAWS,len(SEEDS)))
    # Entry b,s counts how often complete paired traffic seed s occurs in draw b.
    weights=np.zeros((DRAWS+1,len(SEEDS)),dtype='int64')
    weights[0]=1
    np.add.at(weights,(np.arange(1,DRAWS+1)[:,None],sampled_indices),1)
    endpoints={key:pooled(weights@counts) for key,counts in pieces.items()}
    arm_rows=[]
    for (r,d,role,size),m in endpoints.items():
        floor=float(choices.loc[(r,d),'minimum_yield'])
        cap=float(choices.loc[(r,d),'maximum_escape'])
        counts=pieces[r,d,role,size].sum(axis=0)
        names=dict(zip(COUNT_COLUMNS,map(int,counts)))
        result=dict(zip(METRIC_NAMES,map(float,m[0])))
        arm_rows.append(dict(rate=r,deadline=d,role=role,command_bytes=size,minimum_yield_pct=100*floor,
                             maximum_escape_pct=100*cap,frozen_test_limits=margin_verdict(floor,cap,m[0,0],m[0,1]),
                             **names,**result))
    arms=pd.DataFrame(arm_rows)
    arms.to_csv(out/'pooled_arms.csv',index=False)
    contrast_rows=[]
    family={}
    for r in RATES:
        for d in DEADLINES:
            for comp in ("mix","matched","all"):
                controls=[(0,0,'both_local')]
                if r==1100 and d in (10,20) and comp in ('mix','matched'):
                    for size in (8,32):
                        controls.extend([(size,0,'comparator_local'),(size,size,'both_commanded')])
                for qbytes,cbytes,topology in controls:
                    queue=endpoints[r,d,'queue',qbytes]
                    other=endpoints[r,d,comp,cbytes]
                    diff=other-queue  # all columns are comparator minus queue
                    point=diff[0]
                    lo,hi=np.percentile(diff[1:],[2.5,97.5],axis=0)
                    if comp=='mix' and topology=='both_local':
                        family[r,d]=diff[:,-1]
                    for i,name in enumerate(METRIC_NAMES):
                        contrast_rows.append(dict(rate=r,deadline=d,comparator=comp,topology=topology,
                            queue_command_bytes=qbytes,comparator_command_bytes=cbytes,metric=name,
                            queue=queue[0,i],comparator_value=other[0,i],comparator_minus_queue=point[i],
                            pointwise_low=lo[i],pointwise_high=hi[i]))
    # Simultaneous family is the 12 local-start, selected-open-loop cost comparisons only.
    keys=list(family)
    f=np.column_stack([family[k] for k in keys])
    se=f[1:].std(axis=0,ddof=1)
    varying=se>1e-14
    if (~varying).any() and not np.allclose(f[:,~varying],f[:1,~varying],rtol=0,atol=1e-14):
        raise ValueError("Unexpected nonconstant tiny-variance family member.")
    c=0.
    if varying.any():
        maxstat=np.max(np.abs((f[1:,varying]-f[0,varying])/se[varying]),axis=1)
        c=float(np.quantile(maxstat,.95))
    sim_lo=f[0]-c*se
    sim_hi=f[0]+c*se
    sim_lo[~varying]=f[0,~varying]
    sim_hi[~varying]=f[0,~varying]
    contrasts=pd.DataFrame(contrast_rows)
    contrasts["simultaneous_low"]=np.nan
    contrasts["simultaneous_high"]=np.nan
    mask=(contrasts.comparator=='mix')&(contrasts.metric=='cost')&(contrasts.topology=='both_local')
    for j,(r,d) in enumerate(keys):
        rows=mask&(contrasts.rate==r)&(contrasts.deadline==d)
        contrasts.loc[rows,['simultaneous_low','simultaneous_high']]=[sim_lo[j],sim_hi[j]]
    contrasts.to_csv(out/"paired_contrasts.csv",index=False)
    all_local=arms.query("command_bytes==0").copy()
    design_qualified = int(choices.qualified.astype(str).str.lower().isin(('true','1')).sum())
    limits=all_local.groupby("role").frozen_test_limits.value_counts().unstack(fill_value=0)
    result={
        'primary':'Real-IAD, 1100 parts/s, 20 ms, both starts local, J_mix minus J_queue',
        'traffic_seeds':SEEDS,'bootstrap_draws':DRAWS,'bootstrap_rng_seed':BOOTSTRAP_SEED,
        'confidence_scope':'Paired traffic-seed resampling conditional on the previously used held-out image pool and frozen policies; dates, factories and detector refits are not sampled.',
        'local_cost_family_n':len(keys),'max_standardized_deviation_q95':c,
        'exact_constant_family_members':int((~varying).sum()),
        'local_family_favors_queue':int(np.sum(sim_lo>0)),'local_family_favors_mix':int(np.sum(sim_hi<0)),
        'selected_mix_development_qualified_cells':design_qualified,
        'test_limits_by_role':limits.to_dict(orient='index'),
        'test_counts_sha256':digest(folder/'test_seeds.csv.gz'),'design_sha256':digest(folder/'frozen_choices.csv'),
    }
    (out/'analysis_receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    return arms,contrasts,choices,result


if __name__=='__main__':
    here=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,default=here.parent/'experiment/results')
    parser.add_argument('--out',type=Path,default=here/'results')
    args=parser.parse_args()
    bootstrap(args.inputs,args.out)
