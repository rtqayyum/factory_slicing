"""Counterfactual FIFO replay comparing frozen feedback and open-loop camera starts."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
DEFAULT_V2 = HERE.parents[2] / 'revision_v2'
V2 = Path(os.environ.get('V5_V2_SOURCE', DEFAULT_V2)).resolve()
sys.path[:0] = [str(HERE.parent/'sim'), str(V2/'primary'), str(V2/'research')]
from engine import load_pool, make_trace
from study import DEADLINES, DEV_SEEDS, DROP, N, RATES, fit_orders, prepare
from v5sim import compile_engine, replay, replay_mix, schedule


NUMERIC = ['n', 'good', 'bad', 'gr', 'br', 'to', 'nbytes']
DEV_PATH = V2/'primary/results/development_seeds.csv.gz'
SELECTION_PATH = V2/'primary/results/selected_rules.csv'
FRESH = tuple(range(740000,740040))
CANDIDATES = [('all',0)] + [(g,i) for g in ('fixed','greedy') for i in range(5,101,5)]
KEYS = ['rate','deadline','seed']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def shared_marks(seed):
    """SHA-256 maps (block seed, stream ordinal) to a uniform 53-bit mark."""
    marks = np.empty(N)
    for i in range(N):
        key = f'camera-V5-v1|{seed}|{i}'.encode('ascii')
        value = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big')
        marks[i] = (value >> 11) / 2**53
    marks.setflags(write=False)
    return marks


def open_loop(fn, tr, cut, deadline, blocks, marks, group, probability, command=None):
    if group == 'all':
        return replay(fn,tr,cut,deadline,*schedule('all',blocks,deadline),command=command)
    return replay_mix(fn,tr,cut,deadline,blocks,group,marks < probability,command=command)


def count(tr, result):
    y = tr['bad'][DROP:].astype(bool)
    state = result['state'][DROP:]
    released = state == 1
    return dict(n=len(y), good=int((~y).sum()), bad=int(y.sum()),
                gr=int(np.sum(~y & released)), br=int(np.sum(y & released)),
                to=int(np.sum(state == 0)), nbytes=int(result['bytes'][DROP:].sum()),
                staged=int(result['staged'][DROP:].sum()),
                dispatches=int(result['dispatches'][DROP:].sum()),
                polls=int(result['polls'][DROP:].sum()),
                median_ms=float(np.median(result['time'][DROP:])))


def rates(c):
    y, e, b, t = c.gr/c.good, c.br/c.bad, c['nbytes']/c.n, c.to/c.n
    return y,e,b,t,(1-y)+5*e+.10*b/265+.25*t


def save(frame, path):
    if path.name.endswith('.gz'):
        frame.to_csv(path,index=False,compression={'method':'gzip','mtime':0})
    else:
        frame.to_csv(path,index=False)


def reference_rows():
    archive = pd.read_csv(SELECTION_PATH, float_precision='round_trip')
    archive = archive[(archive.cohort == 'Real-IAD') & (archive.scenario == 'reference')]
    return archive.set_index(['rate','deadline'])


def validate_development(results, refs):
    source = pd.read_csv(DEV_PATH, float_precision='round_trip').query("cohort=='Real-IAD'")
    source = source.set_index(['rate','deadline','seed','arm'])
    checked = 0
    for row in results.itertuples():
        if row.role == 'queue':
            arm = refs.loc[(row.rate,row.deadline),'arm']
        elif row.role == 'candidate' and (row.percent == 0 or row.percent == 100):
            arm = row.group
        else:
            continue
        comp = source.loc[(row.rate,row.deadline,row.seed,arm)]
        assert all(int(comp[k]) == getattr(row,k) for k in NUMERIC)
        np.testing.assert_allclose(row.median_ms,comp.median_ms,atol=1e-11,rtol=1e-12)
        checked += 1
    assert checked == len(RATES)*len(DEADLINES)*len(DEV_SEEDS)*4
    return checked


def develop(fn, out, fit, workers):
    design = load_pool('Real-IAD','design')
    assert set(fit['ids']).isdisjoint(design['ids'])
    orders = fit_orders(fit)
    refs = reference_rows()

    def simulate(block):
        rate, seed = block
        tr = make_trace(design,seed,rate,n=N)
        blocks = prepare(tr,design,orders,seed)
        marks = shared_marks(seed)
        records = []
        for deadline in DEADLINES:
            common = dict(rate=rate, deadline=deadline, seed=seed)
            arm = refs.loc[(rate,deadline),'arm']
            queue = replay(fn,tr,design['cut'],deadline,*schedule(arm,blocks,deadline))
            records.append(dict(**common,role='queue',group=arm,percent=-1,**count(tr,queue)))
            for g,pct in CANDIDATES:
                result = open_loop(fn,tr,design['cut'],deadline,blocks,marks,g,pct/100.)
                records.append(dict(**common,role='candidate',group=g,percent=pct,**count(tr,result)))
        return records

    tasks = [(rate,seed) for rate in RATES for seed in DEV_SEEDS]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        records = pd.DataFrame([r for rows in ex.map(simulate,tasks) for r in rows])
    save(records,out/'development_seeds.csv.gz')
    checks = validate_development(records,refs)
    pooled = records.groupby(['rate','deadline','role','group','percent'])[NUMERIC+['staged']].sum()
    selections, screen = [], []
    for (rate,deadline), ref in refs.iterrows():
        cap_y, cap_e = ref.minimum_yield, ref.maximum_escape
        arm = ref.arm
        queue = pooled.loc[(rate,deadline,'queue',arm,-1)]
        y,e,b,t,j = rates(queue)
        assert np.isclose(j,ref.development_cost,rtol=0.,atol=1e-12)
        matched_group = arm.split('_')[0]
        assert matched_group in ('all','fixed','greedy')
        candidates = []
        for index,(g,pct) in enumerate(CANDIDATES):
            c = pooled.loc[(rate,deadline,'candidate',g,pct)]
            y,e,b,t,j = rates(c)
            eligible = y>=cap_y and e<=cap_e
            screen.append(dict(rate=rate,deadline=deadline,group=g,percent=pct,
                               yield_rate=y,escape_rate=e,bytes_per_part=b,timeout_rate=t,
                               cost=j,eligible=eligible,stage_count=c.staged,n=c.n))
            if eligible:
                candidates.append((j,index,g,pct))
        best = min(candidates) if candidates else (None,None,'all',0)
        selections.append(dict(rate=rate,deadline=deadline,queue_arm=arm,
                        static_v3=ref.static_arm,minimum_yield=cap_y,maximum_escape=cap_e,
                        matched_group=matched_group,matched_p=queue.staged/queue.n,
                        mix_group=best[2],mix_p=best[3]/100.,qualified=bool(candidates),
                        n_eligible=len(candidates),n_candidates=len(CANDIDATES)))
    save(pd.DataFrame(screen),out/'development_candidates.csv')
    save(pd.DataFrame(selections),out/'frozen_choices.csv')
    receipt = dict(benchmark='Real-IAD',stage='frozen_before_loading_test_partition',
                   primary=dict(rate=1100,deadline_ms=20,contrast='J_mix_minus_J_queue',command='local'),
                   design_seeds=list(DEV_SEEDS),planned_test_seeds=list(FRESH),
                   shared_mark_definition='top 53 bits of SHA256(ASCII camera-V5-v1|block_seed|stream_ordinal), divided by 2**53',
                   scheduled_fraction_basis='scored arrivals in original design streams',
                   mixture_tie_breaker='all first, then fixed before greedy, lower fraction first',
                   exact_development_seed_arm_checks=checks,index_includes_warmup=True,
                   expected_staging_threshold='u < p',real_iad_cutoff=int(design['cut']),
                   selected_rules_source_sha256=sha(SELECTION_PATH),archive_dev_sha256=sha(DEV_PATH),
                   sha256={name:sha(out/name) for name in ['development_seeds.csv.gz','development_candidates.csv','frozen_choices.csv']})
    (out/'freeze_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('Development frozen and verified; test phase now authorized.',flush=True)


def evaluate(fn, out, fit, workers):
    receipt = json.loads((out/'freeze_receipt.json').read_text())
    assert all(sha(out/n)==h for n,h in receipt['sha256'].items())
    rules = pd.read_csv(out/'frozen_choices.csv',float_precision='round_trip').set_index(['rate','deadline'])
    design = load_pool('Real-IAD','design')
    test = load_pool('Real-IAD','test')
    assert set(test['ids']).isdisjoint(design['ids']) and set(test['ids']).isdisjoint(fit['ids'])
    orders = fit_orders(fit)

    def simulate(block):
        rate,seed = block
        tr = make_trace(test,seed,rate,n=N)
        blocks = prepare(tr,test,orders,seed)
        marks = shared_marks(seed)
        records = []
        for deadline in DEADLINES:
            rule = rules.loc[(rate,deadline)]
            commands = [None,(8,.25),(32,.25)] if rate==1100 and deadline in (10,20) else [None]
            for command in commands:
                common = dict(rate=rate,deadline=deadline,seed=seed,command_bytes=command[0] if command else 0,
                              path_ms=command[1] if command else 0.)
                for role in ('queue','mix','matched','all'):
                    if role=='all' and command is not None:
                        continue
                    if role=='queue':
                        result=replay(fn,tr,test['cut'],deadline,*schedule(rule.queue_arm,blocks,deadline),command=command)
                    elif role=='all':
                        result=open_loop(fn,tr,test['cut'],deadline,blocks,marks,'all',0.,command)
                    else:
                        result=open_loop(fn,tr,test['cut'],deadline,blocks,marks,rule[role+'_group'],rule[role+'_p'],command)
                    records.append(dict(**common,role=role,**count(tr,result)))
        return records

    tasks = [(rate,seed) for rate in RATES for seed in FRESH]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        test_results = pd.DataFrame([row for rows in ex.map(simulate,tasks) for row in rows])
    assert not test_results.duplicated(KEYS+['role','command_bytes']).any()
    assert test_results.groupby(KEYS)[['good','bad','n']].nunique().eq(1).all().all()
    assert len(test_results)==len(FRESH)*(12*4+2*2*3)
    save(test_results,out/'test_seeds.csv.gz')
    summary=dict(number_test_rows=len(test_results), scored_per_cell_per_arm=3000*len(FRESH),
                 per_condition_arrivals_including_warmup=N*len(FRESH), distinct_test_parts=len(np.unique(test['ids'])),
                 test_file_sha256=sha(out/'test_seeds.csv.gz'), freeze_receipt_sha256=sha(out/'freeze_receipt.json'))
    (out/'run_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('Completed',len(test_results),'paired arm/seed results.',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=HERE/'results')
    ap.add_argument('--phase',choices=['all','develop','test'],default='all')
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    fit=load_pool('Real-IAD','fit')
    with TemporaryDirectory() as tmp:
        fn=compile_engine(tmp)
        if args.phase in ('all','develop'):
            develop(fn,args.output,fit,args.workers)
        if args.phase in ('all','test'):
            evaluate(fn,args.output,fit,args.workers)


if __name__=='__main__':
    main()
