"""Independently recompute all published policy selections and paired denominators."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
KEY=['cohort','rate','deadline']
SCENARIOS={'reference':(5,.10,.25), 'escape_1':(1,.10,.25),
           'escape_20':(20,.10,.25), 'bytes_002':(5,.02,.25), 'bytes_030':(5,.30,.25),
           'timeout_0':(5,.10,0), 'timeout_050':(5,.10,.50), 'strict_95_1':(5,.10,.25)}
stages=('fit','design','cal','test')
cohorts=('MANTA','Real-IAD')
for cohort in cohorts:
    folder=ROOT/'research/data'/cohort
    source=pd.read_csv(folder/'predictions.csv.gz').query("split=='random'")
    assert not source.duplicated(['idx','camera']).any()
    sizes=source.groupby('idx').size()
    assert (sizes==5).all()
    donor=source.drop_duplicates('idx').set_index('idx')
    assert set(donor.stage)==set(stages)
    assert (source.groupby('idx')[['stage','bad','product']].nunique()==1).all(axis=None)
    assert (source[['boost','compact','corner']].ge(0) & source[['boost','compact','corner']].le(1)).all(axis=None)
    times=pd.read_csv(folder/'runtime.csv.gz')
    assert set(times['idx']) <= set(donor.index[donor.stage=='design'])
dev=pd.read_csv(ROOT/'primary/results/development_seeds.csv.gz')
test=pd.read_csv(ROOT/'primary/results/test_seeds.csv.gz')
frozen=pd.read_csv(ROOT/'primary/results/selected_rules.csv')
assert not set(dev.seed.unique()) & set(test.seed.unique())
for frame in [dev,test]:
    assert not frame.duplicated(KEY+['seed','arm']).any()
    assert (frame.groupby(KEY+['seed'])[['good','bad','n']].nunique()==1).all(axis=None)
    assert (frame.good+frame.bad==frame.n).all()
    assert ((frame.gr<=frame.good)&(frame.br<=frame.bad)&(frame.to<=frame.n)).all()
    assert (frame.gr+frame.br+frame.to<=frame.n).all()
arms=['all','fixed','greedy']+[f'{g}_{s}_{pct}' for g in ('fixed','greedy') for s in ('busy','free') for pct in (10,30,60)]
counts=dev.groupby(KEY+['arm'])[['good','bad','n','gr','br','to','nbytes']].sum()
test_arms=test.groupby(KEY)['arm'].apply(set)
assert len(frozen)==len(SCENARIOS)*24 and not frozen.duplicated(KEY+['scenario']).any()
for rec in frozen.itertuples():
    key=(rec.cohort,rec.rate,rec.deadline)
    block=counts.loc[key]
    assert set(block.index)==set(arms)
    yr=block.gr/block.good
    er=block.br/block.bad
    strict=rec.scenario=='strict_95_1'
    ymin=max(.95 if strict else .50, yr['all']-.02)
    emax=min(.01 if strict else .05, er['all']+.005)
    beta,gamma,lam=SCENARIOS[rec.scenario]
    J=1-yr+beta*er+gamma*block.nbytes/(265*block.n)+lam*block.to/block.n
    for space,name,flag in [(arms,rec.arm,rec.qualified),(arms[:3],rec.static_arm,rec.static_qualified)]:
        eligible=[i for i in space if yr[i]>=ymin and er[i]<=emax]
        expected=min(eligible,key=lambda i:(J[i],space.index(i))) if eligible else 'all'
        assert name==expected and flag==bool(eligible) and name in test_arms.loc[key],(key,rec.scenario)
    np.testing.assert_allclose([rec.minimum_yield,rec.maximum_escape,rec.development_cost],[ymin,emax,J.loc[rec.arm]])
print(f'{len(frozen)} main and {len(frozen)} static selections reproduced exactly; all stages and paired class denominators passed.')
