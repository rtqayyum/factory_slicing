"""Exact development-frontier and operating-weight analysis of the archived V2 rule set."""
import argparse
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KEYS = ['cohort', 'rate', 'deadline']
COUNTS = ['good', 'bad', 'n', 'gr', 'br', 'nbytes', 'to']
EXAMPLE = ('Real-IAD', 1100, 20)
def objectives(row):
    return (F(int(row.good-row.gr), int(row.good)), F(int(row.br), int(row.bad)),
            F(int(row.nbytes), int(row.n)), F(int(row.to), int(row.n)))
def lex_winner(lines, beta, eligible):
    return min(eligible, key=lambda i: (lines[i][0] + beta*lines[i][1], i))
def pareto(points):
    return [not any(all(u <= v for u,v in zip(q,p)) and any(u < v for u,v in zip(q,p))
                    for q in points) for p in points]
def regions(points, eligible):
    """All positive-width pieces. Exact ties use the declared library order."""
    if not eligible:
        return []
    lines = [(h + F(1,10)*b/265 + F(1,4)*q,e) for h,e,b,q in points]
    knots = {F(0)}
    for i,j in combinations(eligible,2):
        a,e = lines[i]; other,other_e = lines[j]
        if e != other_e:
            t = (other-a)/(e-other_e)
            if t>0: knots.add(t)
    grid = sorted(knots)
    pieces = []
    for left,right in zip(grid,grid[1:]+[None]):
        mid = (left+right)/2 if right is not None else left+1
        idx = lex_winner(lines,mid,eligible)
        if pieces and pieces[-1][2]==idx:
            pieces[-1] = (pieces[-1][0],right,idx)
        else:
            pieces.append((left,right,idx))
    return [(left,right,idx,lex_winner(lines,left,eligible)) for left,right,idx in pieces]

def make_figure(out, frame, test):
    colors = ['#166e68','#c56d2b','#386bad','#874f83']
    fig,(ax,bx) = plt.subplots(1,2,figsize=(7.12,2.55),gridspec_kw={'width_ratios':[1.14,1]})
    ax.set(xlim=(1,21),ylim=(2.18,3.22),xlabel='Good parts held (%)',ylabel='Defective parts released (%)',title='A   Development candidates')
    row=frame.iloc[0];xlim=100*(1-row.y_min); ylim=100*row.e_max
    ax.fill_between([1,xlim],2.18,ylim,color='#e4f1e9',zorder=0)
    ax.plot([1,xlim,xlim],[ylim,ylim,2.18],'--',color='#74977a',lw=1.)
    for nd,sym,c in [(True,'o','#294957'),(False,'x','#8a837f')]:
        band=frame[frame.nondominated==nd]
        ax.scatter(band.hold*100,band.escape*100,marker=sym,s=22,color=c,zorder=3)
    for n,color,(_,r) in zip(range(1,5),colors,test.iterrows()):
        arm=frame.loc[frame.arm.eq(r.arm)].iloc[0]; x,y=100*arm.hold,100*arm.escape
        ax.scatter(x,y,marker='o',s=26,color=color,edgecolor='white',lw=.4,zorder=4)
        offsets={1:(-8,6),2:(4,-10),3:(-9,4),4:(4,-8)}
        ax.annotate(str(n),(x,y),xytext=offsets[n],textcoords='offset points',fontsize=7.5,weight='bold',color=color)
    ax.text(1.6,2.22,'Passes both\npoint screens',fontsize=7,color='#386848')
    ax.legend(handles=[Line2D([],[],marker='o',color='#294957',linestyle='none',markersize=4,label='Nondominated'),
                       Line2D([],[],marker='x',color='#8a837f',linestyle='none',markersize=4,label='Dominated')],
              ncols=2,loc='upper right',frameon=False,handlelength=.8,fontsize=6.5,columnspacing=.7)
    bx.set(xlabel='Good parts held (%)',ylabel='Defective parts released (%)',title='B   Frozen choices on test')
    bx.axhline(ylim,color='#74977a',linestyle='--',lw=1.)
    bx.set(xlim=(4.7,15),ylim=(2.4,3.72))
    bx.text(14.77,ylim+.035,'Frozen escape cap',fontsize=6.7,color='#386848',ha='right')
    for n,color,(_,r) in zip(range(1,5),colors,test.iterrows()):
        x,y=100*(1-r.timely_yield),100*r.escape
        bx.scatter(x,y,s=26,color=color,zorder=4)
        offsets={1:(3,5),2:(-8,-10),3:(3,4),4:(3,4)}
        bx.annotate(str(n),(x,y),xytext=offsets[n],textcoords='offset points',fontsize=8,weight='bold',color=color)
    for a in (ax,bx):
        a.grid(axis='y',alpha=.12)
    labels=[]
    for n,p in enumerate(test.itertuples(),1):
        if np.isinf(p.beta_upper): v=r'$\beta>'+f'{p.beta_lower:.2f}'+r'$'
        else: v=r'$\beta$ '+f'{p.beta_lower:.2f}–{p.beta_upper:.2f}'
        labels.append(f'{n}  {v}')
    handles=[Line2D([],[],marker='o',color=c,linestyle='none',markersize=4.4) for c in colors]
    fig.legend(handles,labels,ncols=4,loc='lower center',fontsize=7,frameon=False,columnspacing=1.2,handlelength=1)
    fig.tight_layout(rect=[0,.105,1,1],pad=.55)
    fig.savefig(out/'cost_frontier.pdf',bbox_inches='tight',pad_inches=.035)
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v2-root',type=Path,default=HERE.parents[1]/'revision_v2')
    parser.add_argument('--output',type=Path,default=HERE/'results')
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    sys.path[:0]=[str(args.v2_root/'research'),str(args.v2_root/'primary')]
    from engine import load_pool,make_trace
    from study import CANDIDATES,TEST_SEEDS,fit_orders,run_arm,metrics
    v2=args.v2_root/'primary'/'results'
    raw=pd.read_csv(v2/'development_seeds.csv.gz')
    archived=pd.read_csv(v2/'selected_rules.csv')
    assert not raw.duplicated(KEYS+['seed','arm']).any()
    data=raw.groupby(KEYS+['arm'])[COUNTS].sum().reset_index()
    fronts=[];selections=[];summaries=[]
    for key,sub in data.groupby(KEYS):
        name=dict(zip(KEYS,key))
        group=sub.set_index('arm').loc[list(CANDIDATES)]
        assert group[['good','bad','n']].nunique().eq(1).all() and len(group)==15
        points=[objectives(r) for r in group.itertuples()]
        y_min=max(F(1,2),1-points[0][0]-F(2,100))
        e_max=min(F(5,100),points[0][1]+F(5,1000))
        screen=[1-h>=y_min and e<=e_max for h,e,b,q in points]
        eligible=[i for i,ok in enumerate(screen) if ok]
        nd=pareto(points)
        arcs=regions(points,eligible)
        for i,(arm,p,ok,nondom) in enumerate(zip(CANDIDATES,points,screen,nd)):
            h,e,b,q=map(float,p)
            fronts.append(dict(**name,arm=arm,hold=h,escape=e,bytes_per_part=b,timeout=q,nondominated=nondom,
                               point_eligible=ok,y_min=float(y_min),e_max=float(e_max)))
        for lo,hi,i,tie in arcs:
            selections.append(dict(**name,beta_lower=float(lo),beta_upper=np.inf if hi is None else float(hi),
                lower_exact=str(lo),upper_exact='inf' if hi is None else str(hi),arm=CANDIDATES[i],
                arm_at_exact_lower=CANDIDATES[tie]))
            assert nd[i]
        for sc,beta in [('escape_1',1),('reference',5),('escape_20',20)]:
            lookup=archived.loc[(archived.cohort==key[0])&(archived.rate==key[1])&(archived.deadline==key[2])&(archived.scenario==sc)].iloc[0]
            analytic=next((CANDIDATES[i] for l,u,i,t in arcs if l<=beta and (u is None or u>beta)), 'all')
            assert lookup.arm==analytic and bool(eligible)==lookup.qualified
        summaries.append(dict(**name,n_rules=15,n_unique_vectors=len(set(points)),n_nondominated=sum(nd),
                              n_eligible=sum(screen),n_eligible_nondominated=sum(a and b for a,b in zip(nd,screen)),
                              n_nondominated_vectors=len({p for p,n in zip(points,nd) if n}),n_weight_regions=len(arcs)))
    frames=pd.DataFrame(fronts);summary=pd.DataFrame(summaries);intervals=pd.DataFrame(selections)
    for f,name in [(frames,'design_frontier'),(summary,'frontier_summary'),(intervals,'weight_regions')]:
        f.to_csv(out/(name+'.csv'),index=False)
    # Freeze every design-defined winner before opening the held-out pool. Evaluate the named regime only.
    subset=lambda df:df[(df.cohort==EXAMPLE[0])&(df.rate==EXAMPLE[1])&(df.deadline==EXAMPLE[2])].copy()
    regimes=subset(intervals);fit=load_pool(EXAMPLE[0],'fit','boost');pool=load_pool(EXAMPLE[0],'test','boost')
    orders=fit_orders(fit); rows=[]
    for seed in TEST_SEEDS:
        trace=make_trace(pool,seed,EXAMPLE[1])
        for arm in regimes.arm:
            result=run_arm(trace,pool,orders,arm,EXAMPLE[2],seed)
            rows.append(dict(seed=seed,arm=arm,**metrics(trace,result)))
    test=pd.DataFrame(rows)
    test.to_csv(out/'heldout_example_seeds.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    sums=test.groupby('arm')[COUNTS].sum().reset_index()
    means=sums.assign(timely_yield=sums.gr/sums.good,escape=sums.br/sums.bad,bytes_per_part=sums.nbytes/sums.n,timeout=sums.to/sums.n)
    merged=regimes.merge(means,on='arm',validate='1:1');merged.to_csv(out/'heldout_example.csv',index=False)
    available=pd.read_csv(v2/'test_seeds.csv.gz').query("cohort=='Real-IAD' and rate==1100 and deadline==20")
    exact=available.merge(test,on=['seed','arm'],suffixes=('_old','_new'))
    for col in COUNTS: np.testing.assert_array_equal(exact[col+'_old'],exact[col+'_new'])
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False}):
        make_figure(out,subset(frames),merged)
    print(merged[['arm','beta_lower','beta_upper','timely_yield','escape','bytes_per_part']].to_string(index=False))
    print(subset(summary).to_string(index=False))
    print(f"Verified {len(archived[archived.scenario.isin(['escape_1','reference','escape_20'])])} published choices.")
if __name__=='__main__':
    main()
