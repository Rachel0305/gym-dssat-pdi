import csv
from pathlib import Path
from collections import defaultdict
import statistics as st
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/ppo_benchmark_figure_pilot'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
sites=['HL','FQ','SY','LC','YC']
def read(path):
    with (ROOT/path).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))
def save(fig,name):
    for ext in ('pdf','png'):
        fig.savefig(OUT/f'{name}.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
def panel(n):
    return plt.subplots(1,n,figsize=(3.2*n,3.1),layout='constrained',squeeze=False)
def group(rows, keys):
    result=defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys)].append(row)
    return result

pairs=group(read('results/ppo_top8_expert_paired_2014_2023.csv'),['site'])
names=['PPO Top 8','Expert','Farmer','DSSAT auto','Null']
labels=['Yield (kg/ha)','Irrigation (mm)','N applied (kg N/ha)']
baseline={}
for site in sites:
    rows=pairs[site,]
    assert len(rows)==80
    baseline[site]=[tuple(st.mean(float(r[k]) for r in rows) for k in ('ppo_yield','ppo_irrigation','ppo_n'))]
    source=read(rows[0]['expert_source'])
    keys={'SY':('final_grain_kg_ha','irrigation_mm','nitrogen_kg_ha'),
          'LC':('grain_yield_kg_ha','actual_irrigation_mm','actual_nitrogen_kg_ha'),
          'YC':('grain_yield_kg_ha','actual_irrigation_mm','actual_nitrogen_kg_ha')}.get(site,('grain_yield_kg_ha','total_irrigation_mm','total_n_kg_ha'))
    for scenario in ('official_extension_expert','recorded_farmer_template','dssat_auto_external_n','null'):
        r=[v for v in source if v['scenario']==scenario]
        assert sorted(int(v['year']) for v in r)==list(range(2014,2024)),(site,scenario)
        baseline[site].append(tuple(st.mean(float(v[k]) for v in r) for k in keys))
with (OUT/'baseline_means.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f);w.writerow(['site','strategy',*labels])
    w.writerows((site,name,*v) for site in sites for name,v in zip(names,baseline[site]))
fig,axes=panel(3)
for j,a in enumerate(axes[0]):
    for k,name in enumerate(names):
        a.bar(np.arange(5)+(k-2)*.16,[baseline[s][k][j] for s in sites],.15,label=name)
    a.set(xticks=range(5),xticklabels=sites,ylabel=labels[j])
axes[0,0].legend(frameon=False,fontsize=7)
save(fig,'02_baselines')

fig,a=plt.subplots(figsize=(6.4,3.5),layout='constrained')
v=[[float(r['delta_yield']) for r in pairs[site,]] for site in sites]
a.boxplot(v,whis=(0,100))
a.axhline(0,color='gray',linewidth=.8)
a.set(xticks=range(1,6),xticklabels=[f'{site}\n{sum(x<0 for x in d)}/80' for site,d in zip(sites,v)],ylabel='Yield difference vs expert (kg/ha)')
save(fig,'03_yield_tail')

raw=group(read('2V02/deliverables/all_80_policy_800_year_metrics.csv'),['site','regime','seed'])
metrics=('grain_yield_kg_ha','total_irrigation_mm','total_n_kg_ha','PFP_N')
fig,axes=panel(4)
for j,a in enumerate(axes[0]):
    for i,site in enumerate(sites):
        for k,regime in enumerate(('historical','augmented')):
            for (ss,rr,seed),rows in raw.items():
                if (ss,rr)!=(site,regime) or (ss,rr,seed)==('FQ','historical','7'):
                    continue
                data=[float(r[metrics[j]]) for r in rows if r[metrics[j]]]
                if data:
                    a.scatter(i+(k-.5)*.28+(int(seed)-3.5)*.022,st.mean(data),s=11,color=['#36546A','#B25735'][k])
    a.set(xticks=range(5),xticklabels=sites,ylabel=(*labels,'PFP-N (kg/kg N)')[j])
fig.suptitle('Historical (blue) and augmented (rust) training')
save(fig,'04_seed_variation')

runs=group([r for r in read('results/ppo_run_provenance_training_metrics.csv') if r['run_manifest']],['site','regime'])
fig,axes=plt.subplots(2,2,figsize=(7,5),layout='constrained')
for (key,rows),a in zip(sorted(runs.items()),axes.flat):
    for r in rows:
        p=Path(r['run_manifest']).parent
        logs=list((ROOT/p).glob('*episode*summary.csv'))
        if len(logs)!=1:continue
        v=np.array([float(x['episode_return']) for x in read(logs[0]) if x.get('status')=='completed' and x.get('episode_return')])
        if len(v)>=50:
            a.plot(np.arange(50,len(v)+1),np.convolve(v,np.ones(50)/50,mode='valid'),alpha=.65,linewidth=.9)
    a.set(title=' / '.join(key),xlabel='Completed episodes',ylabel='50-episode mean return')
save(fig,'05_training_return')

rng=np.random.default_rng(2026)
weights=rng.dirichlet([1,1,1],10000)
fig,a=plt.subplots(figsize=(7,3.3),layout='constrained')
frequency=[]
for site in sites:
    values=np.array(baseline[site])*np.array([1,-1,-1])
    norm=values/np.where(np.linalg.norm(values,axis=0)>0,np.linalg.norm(values,axis=0),1)
    weighted=norm[None,:,:]*weights[:,None,:]
    hi=np.linalg.norm(weighted-weighted.max(axis=1,keepdims=True),axis=2)
    lo=np.linalg.norm(weighted-weighted.min(axis=1,keepdims=True),axis=2)
    score=np.divide(lo,lo+hi,out=np.zeros_like(lo),where=(lo+hi)>0)
    frequency.append(np.bincount(score.argmax(axis=1),minlength=5)/len(weights))
for k,name in enumerate(names):
    a.bar(np.arange(5)+(k-2)*.16,np.array(frequency)[:,k],.15,label=name)
a.set(xticks=range(5),xticklabels=sites,ylabel='First-rank frequency')
a.legend(frameon=False,ncol=3,fontsize=8)
save(fig,'06_preference_ranking')

data=read('results/five_site_strategy_screen_233/all_48_strategy_screen.csv')
fig,axes=panel(3)
for a,key,label in zip(axes[0],('irrigation_events_per_year','small_15mm_fraction','distinct_action_schedules'),('Irrigations per season','Share of irrigations at or below 15 mm','Distinct schedules across years')):
    for i,site in enumerate(sites):
        v=[float(r[key]) for r in data if r['site']==site and r[key]]
        a.scatter(i+np.linspace(-.14,.14,len(v)),v,s=12,color='#36546A')
    a.set(xticks=range(5),xticklabels=sites,ylabel=label)
save(fig,'07_management_behavior')