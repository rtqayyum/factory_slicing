"""Render the primary cost contrasts and absolute outcome table from saved CSVs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter
import numpy as np
import pandas as pd


NAVY = '#15596D'
ORANGE = '#B55428'
GREY = '#44505A'
LIGHT = '#D9DFE2'


def point(ax, y, x, low, high, color, marker='o', hollow=False):
    ax.errorbar(x, y, xerr=[[x-low],[high-x]], color=color, ecolor=color,
                fmt=marker, markersize=4.4, capsize=2.5, capthick=1,
                markeredgewidth=1.0, linewidth=1.2,
                markerfacecolor='white' if hollow else color, zorder=3)


def style(ax, limits, ticks):
    ax.set_xlim(*limits)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.grid(axis='x',color=LIGHT,linewidth=.55)
    ax.axvline(0,color=GREY,linewidth=.8)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color(LIGHT)
    ax.tick_params(axis='y',length=0,pad=5)
    ax.tick_params(axis='x',width=.7,color=LIGHT)


def render(results, design, yoke):
    df=pd.read_csv(results/'paired_contrasts.csv')
    df=df[(df.rate==1100)&(df.deadline==20)&df.metric.eq('cost')]
    swap=pd.read_csv(yoke).set_index('metric')
    def select(comp,topo,size):
        sub=df[df.comparator.eq(comp)&df.topology.eq(topo)&df.queue_command_bytes.eq(size)]
        if len(sub)!=1:raise ValueError(f'Expected one comparison for {comp}, {topo}, {size}.')
        return sub.iloc[0]
    def xyz(row):return [row.comparator_minus_queue,row.pointwise_low,row.pointwise_high]
    plt.rcParams.update({
        'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8.2,
        'xtick.labelsize':7.4,'ytick.labelsize':8,'pdf.fonttype':42,'ps.fonttype':42,
        'axes.unicode_minus':True,'savefig.facecolor':'white',
    })
    fig, (a,b)=plt.subplots(1,2,figsize=(7.16,2.36),gridspec_kw={'width_ratios':[1.10,1.0]})
    fig.subplots_adjust(left=.192,right=.983,bottom=.245,top=.82,wspace=.51)
    a.set_title('A   Comparison with local starts',loc='left',fontweight='semibold',fontsize=8.4,pad=11)
    labels=['All five','Rate-matched mix','Swapped sequence','Selected mix']
    seek=['all','matched','swap','mix']
    for i,k in enumerate(seek):
        if k=='swap':
            row=swap.loc['normalized_cost']
            vals=[row.donor_minus_live,row.dyad_ci_low,row.dyad_ci_high]
        else:
            vals=xyz(select(k,'both_local',0))
        point(a,3-i,*vals,NAVY,marker='o' if k!='swap' else 's',
              hollow=k not in ('all','mix'))
    a.set_yticks([3,2,1,0],labels)
    a.set_ylim(-.50,3.45)
    style(a,(-.050,.148),[-.05,0,.05,.10])
    a.set_xlabel(r'$J_{\mathrm{comparator}}-J_{\mathrm{queue}}$')
    b.set_title('B   Cost of remote starts',loc='left',fontweight='semibold',fontsize=8.4,pad=11)
    point(b,2,*xyz(select('mix','both_local',0)),GREY,'D')
    for y,size in [(1,8),(0,32)]:
        point(b,y+.115,*xyz(select('mix','comparator_local',size)),ORANGE,'o')
        point(b,y-.115,*xyz(select('mix','both_commanded',size)),NAVY,'s',hollow=True)
    b.set_yticks([2,1,0],['Local start','8 bytes','32 bytes'])
    b.set_ylim(-.58,2.42)
    style(b,(-.231,.015),[-.20,-.15,-.10,-.05,0])
    b.set_xlabel(r'$J_{\mathrm{selected\ mix}}-J_{\mathrm{queue}}$')
    legend_handles=[
        Line2D([],[],marker='o',linestyle='none',markerfacecolor=ORANGE,markeredgecolor=ORANGE,markersize=4.5,label='Queue rule only'),
        Line2D([],[],marker='s',linestyle='none',markerfacecolor='white',markeredgecolor=NAVY,markersize=4.5,label='Both policies'),
    ]
    b.legend(handles=legend_handles,loc='upper left',bbox_to_anchor=(0.00,1.035),borderaxespad=0,
             frameon=False,handletextpad=.20,columnspacing=.5,ncol=2,fontsize=6.45)
    fig.savefig(results/'open_loop_comparison.pdf',metadata={'Title':'Open-loop comparators and first-command cost','CreationDate':None})
    plt.close(fig)


if __name__=='__main__':
    here=Path(__file__).resolve().parent
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results',type=Path,default=here/'results')
    ap.add_argument('--design',type=Path,default=here.parent/'experiment/results/frozen_choices.csv')
    ap.add_argument('--yoke',type=Path,default=here.parent/'yoke/results/yoke_contrasts.csv')
    args=ap.parse_args()
    render(args.results,args.design,args.yoke)
