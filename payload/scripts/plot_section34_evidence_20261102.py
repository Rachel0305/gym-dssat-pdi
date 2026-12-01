"""Section 3.4: verified archived endpoints and local paired probes only."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/section34_evidence_20261102'
OUT=BASE/'figures_v3'
OUT.mkdir(exist_ok=False)
def read(name):
    with (BASE/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
p=read('all_120_verified_policies.csv'); g=read('table34_seed_and_behavior.csv')
q=read('tableS34_all_paired_replays.csv'); m=read('table34_local_action_probe.csv')
S=['SY','HL','LC','YC','FQ']; R=['historical','augmented','forecast']
C=['#246B8E','#B48140','#7C689A']; names=['Historical','Augmented','Perfect forecast']
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':7,'axes.titlesize':8,'axes.labelsize':7,'xtick.labelsize':6.5,'ytick.labelsize':6.5,'legend.fontsize':6.5,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'svg.fonttype':'none','pdf.fonttype':42,'legend.frameon':False})
def label(ax,s):ax.text(-.12,1.06,s,transform=ax.transAxes,fontweight='bold',fontsize=9)
def save(fig,name):
    for ext in ['png','svg','pdf']:fig.savefig(OUT/f'{name}.{ext}',dpi=300,facecolor='white')
    plt.close(fig)

fig=plt.figure(figsize=(183/25.4,7.1))
gs=fig.add_gridspec(3,1,height_ratios=[1.1,.8,1.05],left=.12,right=.98,bottom=.1,top=.91,hspace=.65)
ax=fig.add_subplot(gs[0]); ax.axhline(0,color='.5',lw=.6);ax.axhline(-5,color='.6',ls=':',lw=.7)
for j,r in enumerate(R):
    for i,s in enumerate(S):
        rr=sorted([x for x in p if x['site']==s and x['regime']==r],key=lambda x:int(x['seed']))
        yy=[float(x['yield_delta_pct']) for x in rr]
        ax.scatter(i+(j-1)*.23+np.linspace(-.055,.055,8),yy,s=14,color=C[j],alpha=.85,edgecolors='white',linewidths=.3)
        ax.plot([i+(j-1)*.23-.075,i+(j-1)*.23+.075],[np.mean(yy)]*2,color=C[j],lw=1.6)
ax.set(xticks=range(5),xticklabels=S,ylabel='Mean yield vs reference (%)',title='All policies: ten-year mean yield');label(ax,'a')
fig.legend(handles=[Line2D([],[],marker='o',ls='',color=c,label=n,markersize=4) for c,n in zip(C,names)],loc='upper center',bbox_to_anchor=(.55,.985),ncol=3)
ax=fig.add_subplot(gs[1])
for j,r in enumerate(R):
    yy=[float(next(x for x in g if x['site']==s and x['route']==r)['seed_yield_SD']) for s in S]
    ax.scatter(np.arange(5)+(j-1)*.18,yy,color=C[j],s=25,marker=['o','s','^'][j])
ax.set(xticks=range(5),xticklabels=S,ylabel='Between-seed SD (kg ha$^{-1}$)',ylim=(0,1800),title='Spread of policy-specific ten-year mean yields');label(ax,'b')
fields=['below_yield_floor','resource_excess','small_irrigation_excess','frequency_excess','fixed_schedule']
titles=['Yield below\n95% of reference','Irrigation or N\nabove reference','Too many small\nirrigations','Too frequent\nirrigation','Fixed annual\nschedule*']
sub=gs[2].subgridspec(1,5,wspace=.25)
for col,(field,title) in enumerate(zip(fields,titles)):
    ax=fig.add_subplot(sub[col])
    for y in range(5):ax.axhline(y,color='#eeeeee',lw=.6,zorder=0)
    for j,r in enumerate(R):
        xx=[int(next(x for x in g if x['site']==s and x['route']==r)[field]) for s in S]
        ax.scatter(xx,np.arange(5)+(j-1)*.2,color=C[j],marker=['o','s','^'][j],s=20,zorder=3,edgecolors='white',linewidths=.35)
    ax.set(xlim=(-.5,8.5),ylim=(4.5,-.5),xticks=[0,2,4,6,8],yticks=range(5),yticklabels=S if col==0 else [],title=title)
    ax.tick_params(axis='y',length=0)
    ax.spines['left'].set_visible(False)
    if col==0:label(ax,'c')
fig.text(.55,.045,'Number of policies (out of 8)',ha='center',fontsize=7)
fig.text(.12,.015,'Labels may overlap. *Fixed schedules describe behaviour, not failure.',fontsize=6)
save(fig,'figure34_1_seed_variation')

fig,axes=plt.subplots(2,2,figsize=(183/25.4,5.15));fig.subplots_adjust(left=.11,right=.98,bottom=.12,top=.88,wspace=.43,hspace=.6)
spec=[('delta_MC_return','Remaining return difference','Actual return and one-step TD'),('delta_yield','Yield difference (kg ha$^{-1}$)','Grain yield'),('delta_I','Irrigation difference (mm)','Seasonal irrigation'),('delta_N','N difference (kg N ha$^{-1}$)','Seasonal nitrogen')]
for idx,(ax,(field,ylabel,title)) in enumerate(zip(axes.flat,spec)):
    ax.axhline(0,color='.55',ls=':',lw=.7)
    for i,s in enumerate(S):
        rr=sorted([x for x in q if x['site']==s],key=lambda x:int(x['rep']))
        yy=[float(x[field]) for x in rr]
        ax.scatter(i+np.array([-.08,0,.08]),yy,s=24,facecolors='none',edgecolors=C[0],linewidths=.8)
        ax.plot([i-.12,i+.12],[np.mean(yy)]*2,color=C[0],lw=1.5)
        if idx==0:
            td=float(next(x for x in m if x['site']==s)['delta_TD_score'])
            ax.scatter(i+.22,td,s=24,marker='D',color=C[1])
    ax.set(xticks=range(5),xticklabels=S,ylabel=ylabel,title=title,xlim=(-.45,4.5));label(ax,'abcd'[idx])
    if idx==3:ax.set_ylim(-1,1)
fig.legend(handles=[Line2D([],[],marker='o',mfc='none',ls='',color=C[0],label='Paired rollout (all 3)'),Line2D([],[],color=C[0],label='Rollout mean'),Line2D([],[],marker='D',ls='',color=C[1],label='One-step TD difference')],loc='upper center',ncol=3,bbox_to_anchor=(.54,.98))
fig.text(.11,.025,'All differences: alternative − original. One state per site; forecast seed 0, year 2014. No confidence intervals.',fontsize=6.3)
save(fig,'figure34_2_local_action_probe')
manifest={str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in [Path(__file__),BASE/'figure_contract.md',*[BASE/n for n in ['all_120_verified_policies.csv','table34_seed_and_behavior.csv','tableS34_all_paired_replays.csv','table34_local_action_probe.csv']]]}
(OUT/'source_sha256.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(OUT)
