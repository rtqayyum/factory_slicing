"""Finite, development-selected arrival policies for five-camera FIFO reporting."""
from pathlib import Path
from itertools import combinations
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'research'))
from engine import run

COHORTS=('MANTA','Real-IAD')
RATES=(250,900,1100)
DEADLINES=(5,10,15,20)
STATIC=('all','fixed','greedy')
SWITCHES=(10,30,60)
ADAPT=tuple(f'{group}_{side}_{pct}' for group in ('fixed','greedy') for side in ('busy','free') for pct in SWITCHES)
CANDIDATES=STATIC+ADAPT
EXTRA=('random','single','always_poll')
REFERENCE=(5.0,.10,.25)
SCENARIOS={'reference':REFERENCE,'escape_1':(1,.10,.25),'escape_20':(20,.10,.25),
           'bytes_002':(5,.02,.25),'bytes_030':(5,.30,.25),
           'timeout_0':(5,.10,0),'timeout_050':(5,.10,.50),
           'strict_95_1':REFERENCE}
N,DROP=3500,500
DEV_SEEDS=tuple(range(1000,1008)); TEST_SEEDS=tuple(range(20))

def conditional_entropy(codes,y):
    """Empirical conditional H(label | current joint quantized view tuple)."""
    n=np.bincount(codes); bad=np.bincount(codes,weights=y,minlength=len(n))
    total=0.
    for k in (bad,n-bad):
        occupied=k>0
        total-=np.sum(k[occupied]*np.log2(k[occupied]/n[occupied]))
    return total/len(y)

def fit_orders(pool):
    orders={}
    for p,name in enumerate(pool['names']):
        rows=pool['indices']==p
        scores=pool['scores'][rows]; truth=pool['bad'][rows].astype(int)
        bins=np.stack([np.searchsorted(np.unique(np.quantile(col,[.25,.50,.75])),col)
                       for col in scores.T],axis=1)
        joint=np.zeros(len(truth),int); remaining=list(range(5)); rank=[]
        while remaining:
            v=min(remaining,key=lambda j:(conditional_entropy(4*joint+bins[:,j],truth),j))
            joint=4*joint+bins[:,v];rank.append(v);remaining.remove(v)
        orders[str(name)]=tuple(rank)
    return orders

def prepare(trace,pool,orders,seed):
    masks=np.asarray(trace['masks'],dtype='int32')
    k=np.asarray([int(m).bit_count() for m in masks])
    order=np.asarray([orders[str(n)] for n in pool['names']],int)[trace['indices']]
    ranking=np.random.default_rng(89121+seed).random((len(k),5)).argsort(axis=1)
    def prefix(ordering,counts):
        active=np.arange(5)[None,:]<counts[:,None]
        return np.sum((1<<ordering)*active,axis=1).astype('int32')
    return {'all':(31,0.), 'fixed':(masks,trace['timers']),
            'greedy':(prefix(order,k),trace['timers']),
            'random':(prefix(ranking,k),trace['timers']),
            'single':(prefix(order,np.ones_like(k)),trace['timers'])}

def run_arm(trace,pool,orders,arm,deadline,seed,prepared=None,**link_options):
    blocks=prepared if prepared is not None else prepare(trace,pool,orders,seed)
    if arm in blocks or arm=='always_poll':
        strategy='fixed' if arm=='always_poll' else arm
        return run(trace,pool['cut'],deadline,*blocks[strategy],unconditional=arm=='always_poll',**link_options)
    group,side,pct=arm.split('_')
    low,high=('all',group) if side=='busy' else (group,'all')
    return run(trace,pool['cut'],deadline,*blocks[low],*blocks[high],
               switch_ms=deadline*int(pct)/100.,**link_options)

def metrics(trace,res,drop=DROP):
    truth=np.asarray(trace['bad'][drop:],bool)
    state=res['state'][drop:];pas=state==1
    return dict(n=len(state),good=int((~truth).sum()),bad=int(truth.sum()),
        gr=int(pas[~truth].sum()),br=int(pas[truth].sum()),to=int((state==0).sum()),
        nbytes=int(res['bytes'][drop:].sum()), high=int(np.asarray(res['high'][drop:]).sum()),
        median_ms=float(np.median(res['time'][drop:])))

def summarize_counts(data):
    out=data.copy()
    out['yield']=out.gr/out.good;out['escape']=out.br/out.bad
    out['bytes']=out.nbytes/out.n;out['timeout']=out.to/out.n
    return out

def cost(data,weights):
    beta,gamma,lam=weights
    return (1-data['yield'])+beta*data.escape+gamma*data.bytes/265.+lam*data.timeout

def select(cells,weights=REFERENCE,strict=False,allowed=CANDIDATES):
    a=cells.loc['all']
    ymin=max(.95 if strict else .50,a['yield']-.02)
    emax=min(.01 if strict else .05,a.escape+.005)
    eligible=[arm for arm in allowed if cells.loc[arm,'yield']>=ymin and cells.loc[arm,'escape']<=emax]
    if not eligible:return 'all',False,ymin,emax
    winner=min(eligible,key=lambda arm:(cost(cells.loc[arm],weights),allowed.index(arm)))
    return winner,True,ymin,emax

def load_rules(path=None):
    p=Path(path or HERE/'results/selected_rules.csv')
    df=pd.read_csv(p);df=df[df.scenario.eq('reference')]
    return {(r.cohort,int(r.rate),int(r.deadline)):r.arm for r in df.itertuples()}
