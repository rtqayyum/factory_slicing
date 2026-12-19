"""Plot two previously evaluated fixed-detector scheduling controls."""
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parent
busy = pd.read_csv(BASE / 'inputs' / 'busy_two_wave.csv')
clock = pd.read_csv(BASE / 'inputs' / 'recorded_cadence.csv')
cohorts = [('MANTA', 'MANTA-Tiny'), ('Real-IAD', 'Real-IAD')]
arms = [
    ('eager', 'All five', '#475969', 'o', '-'),
    ('two_wave_unconditional', 'Always poll', '#B4683B', '^', ':'),
    ('staged_queued_32B', 'Conditional staged', '#00827B', 's', '--'),
]
assert busy.shape[0] == 24 and clock.shape[0] == 4
assert set(busy.rate_parts_s) == {1100} and set(clock.deadline_ms) == {10}
assert (busy.cutoff == busy.cohort.map({'MANTA': 12, 'Real-IAD': 615})).all()
assert (clock.cutoff == clock.cohort.map({'MANTA': 12, 'Real-IAD': 615})).all()
assert not busy.duplicated(['cohort', 'deadline_ms', 'policy']).any()
assert not clock.duplicated(['cohort', 'tasks_per_panel']).any()

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                     'pdf.fonttype': 42, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.axisbelow': True})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.3, 3.32),
                             gridspec_kw={'width_ratios':[1.38, 1]})
fig.subplots_adjust(left=.078, right=.963, bottom=.268, top=.795, wspace=.57)
ax.set_title('A   Busy shared link', loc='left', x=-.08, y=1.17, fontweight='bold', fontsize=10)
bx.set_title('B   Recorded panel cadence, 10 ms', loc='left', x=-.38, y=1.17, fontweight='bold', fontsize=10)
for base, (cohort, name) in zip([0, 4.55], cohorts):
    for arm, label, color, marker, style in arms:
        frame = busy.loc[(busy.cohort == cohort) & (busy.policy == arm)].sort_values('deadline_ms')
        assert list(frame.deadline_ms) == [5, 10, 15, 20]
        ax.plot(base + np.arange(4), frame.timely_good_pct, color=color,
                marker=marker, linestyle=style, linewidth=1.4, markersize=4,
                label=label if base == 0 else None, markerfacecolor='white' if arm=='eager' else color)
    ax.text(base+1.5, 1.038, name, transform=transforms.blended_transform_factory(ax.transData, ax.transAxes),
            ha='center', fontsize=8.6)
ax.axvline(3.78, color='#C6CDCC', lw=.8)
ax.set_xticks(np.r_[np.arange(4), 4.55+np.arange(4)], ['5','10','15','20']*2)
ax.set(xlabel='Deadline (ms)', ylabel='Good parts authorized on time (%)', ylim=(-3,102))
ax.yaxis.set_major_locator(MultipleLocator(20))
ax.grid(axis='y',color='#DFE5E4',lw=.65)
ax.legend(loc='upper center',bbox_to_anchor=(.51,-.31),ncol=3,frameon=False,
          handlelength=1.7,handletextpad=.35,columnspacing=1,fontsize=7.6)
order = [(1,'MANTA'),(1,'Real-IAD'),(8,'MANTA'),(8,'Real-IAD')]
for y,(tasks, cohort) in zip([3.4,2.6,1.0,.2],order):
    r = clock.loc[(clock.tasks_per_panel==tasks) & (clock.cohort==cohort)].iloc[0]
    delta = r.stage_yield_gain_pp
    bx.errorbar(delta,y,xerr=[[delta-r.gain_simul_low95],[r.gain_simul_high95-delta]],
                fmt='o',color='#087C76',capsize=3,markersize=5,linewidth=1.4)
    bx.annotate(f'{delta:+.2f}' if abs(delta)>1e-8 else '0.00', (delta, y),
                xytext=(0,6),textcoords='offset points',fontsize=7.7,ha='center')
for y,label in [(4.22,'One job per panel'), (1.82,'Eight simultaneous jobs')]:
    bx.text(-.37,y,label,transform=transforms.blended_transform_factory(bx.transAxes,bx.transData),
            fontsize=8, fontweight='bold',color='#485963')
bx.set_yticks([3.4,2.6,1,.2],['MANTA-Tiny','Real-IAD']*2)
bx.set(xlim=(-10,10),ylim=(-.35,4.55),xlabel='Staged minus all five (percentage points)')
bx.set_xticks([-10,-5,0,5,10])
bx.grid(axis='x',color='#DFE5E4',lw=.65)
bx.axvline(0,color='#87949B',linewidth=.9)
bx.tick_params(axis='y',length=0)
bx.spines['left'].set_visible(False)
for ax_ in (ax,bx):
    ax_.spines['bottom'].set_color('#9EA9AD')
ax.spines['left'].set_color('#9EA9AD')
fig.savefig(BASE / 'supporting_controls.pdf',bbox_inches='tight',pad_inches=.055,
            metadata={'CreationDate':None,'ModDate':None})
plt.close(fig)
