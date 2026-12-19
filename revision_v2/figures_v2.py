"""Generate the erasure bound, transfer of the escape screen and the held-out escape margins."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'research'))
from engine import load_pool
out=root/'publication';out.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,
                     'axes.spines.right':False,'axes.spines.top':False})
colors=['#0f7770','#c06a32','#3c5f8d']
x=np.linspace(0,.10,101)
fig,axes=plt.subplots(1,2,figsize=(6.95,2.45),sharey=True)
for j,(axis,c) in enumerate(zip(axes,['MANTA','Real-IAD'])):
    for source,label,color,ls in zip(['boost','compact','corner'],['Boosting','ExtraTrees','Corner logistic'],colors,['-','--','-.']):
        pool=load_pool(c,'test',source);q=pool['scores'][pool['bad']==0]
        y=np.zeros(len(x))
        for mask in range(32):
            v=[v for v in range(5) if mask&(1<<v)];k=len(v)
            y+=(1-x)**k*x**(5-k)*(q[:,v].sum(1)+255*(5-k)<pool['cut']).mean()
        axis.plot(100*x,100*y,color=color,ls=ls,lw=1.7,label=label)
        axis.scatter(2,100*y[20],s=17,color=color,zorder=4)
    axis.axhline(50,color='#555',ls=':',lw=1)
    axis.set(title=['MANTA-Tiny','Real-IAD'][j],xlabel='Per-report erasure probability (%)',xlim=(0,10),ylim=(0,104),xticks=[0,2,5,10])
    axis.grid(axis='y',alpha=.16)
axes[0].set_ylabel('Upper bound on good-part yield (%)')
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles+[Line2D([0],[0],color='#555',ls=':',lw=1)],labels+['50% reference floor'],loc='lower center',ncol=4,frameon=False)
fig.tight_layout(rect=[0,.12,1,1]);fig.savefig(out/'yield_ceiling.pdf',bbox_inches='tight',pad_inches=.035);plt.close(fig)

p=pd.read_csv(root/'primary/results/heldout_selections.csv').query("scenario=='reference' and cohort=='Real-IAD'")
c=pd.read_csv(root/'confirmation/results/confirmation_cells.csv').query("cohort=='Real-IAD'")
dev=pd.read_csv(root/'primary/results/development_seeds.csv.gz')
d=dev.groupby(['cohort','rate','deadline','arm'])[['bad','br']].sum().reset_index()
d['edev']=d.br/d.bad
m=p.merge(c[['rate','deadline','escape']],on=['rate','deadline'],suffixes=('','_new')).merge(d[['cohort','rate','deadline','arm','edev']],on=['cohort','rate','deadline','arm'])
fig,axes=plt.subplots(1,3,figsize=(7.05,2.4),sharey=True)
for axis,(rate,group) in zip(axes,m.sort_values(['rate','deadline']).groupby('rate')):
    axis.axhline(0,lw=1,color='#4b535b')
    for field,label,marker,offset,col in [('edev','Development','s',-.55,'#70828c'),('escape','Primary traffic','o',0,colors[0]),('escape_new','Fresh traffic','^',.55,colors[1])]:
        axis.plot(group.deadline+offset,100*(group[field]-group.maximum_escape),marker,ms=5.2,color=col,label=label)
    axis.set(title=f'{rate:,} parts/s',xticks=[5,10,15,20],xlabel='Deadline (ms)',xlim=(3,22))
    axis.grid(axis='y',alpha=.16)
axes[0].set_ylabel('Escape rate minus cap\n(percentage points)')
h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,ncol=3,loc='lower center',frameon=False)
fig.tight_layout(rect=[0,.13,1,1]);fig.savefig(out/'escape_margins.pdf',bbox_inches='tight',pad_inches=.035);plt.close(fig)
