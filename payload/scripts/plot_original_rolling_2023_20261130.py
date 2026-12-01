"""Plot verified actual 2023 trajectories using the established two-row style."""
from pathlib import Path
import json,hashlib,shutil,time,html
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as md
R=Path(__file__).resolve().parents[1];B=R/'results/original_7_14_all_sites_models_10years_20261130';O=B/'daily_comparisons_2023';O.mkdir(exist_ok=True)
helper=R/'scripts/replay_five_site_balanced_checkpoints.py';s=helper.read_text(encoding='utf-8-sig');ns={'__file__':str(helper)};exec(compile(s[:s.index('for row in pd.read_csv')],'plot_setup','exec'),ns);layout=ns['layout']
def get(p):return json.loads(p.read_text(encoding='utf-8'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def backup(p):
 if p.exists():
  target=R/'backups/original_rolling_20261130/figures'/str(int(time.time()))/p.relative_to(R);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
def load_daily(source,site,method,arm,station):
 dest=O/'tables'/f'{site}_{method}'/arm;dest.mkdir(parents=True,exist_ok=True)
 for name in ['Weather.OUT','PlantGro.OUT','SoilWat.OUT','MgmtEvent.OUT']:
  content=(source/name).read_text(encoding='latin-1');marker=content.rfind('*DSSAT Cropping System Model');assert marker>=0;target=dest/name
  if not target.exists() or target.read_text(encoding='latin-1')!=content[marker:]:target.write_text(content[marker:],encoding='latin-1')
 layout.STATION=station;layout.SITE=site;d=layout.daily_from_snapshot(dest,2023,arm).sort_values('date');assert not d.date.duplicated().any();return d
rows=[];metrics=[]
for cp in sorted((B/'cases').glob('*/*/2023/complete.json')):
 result=get(cp);site=result['site'];method=result['method'];root=cp.parent;original=root/'branches/original'
 assisted=(R/get(root/'reuse.json')['source']/'branches/actual_verification') if result['reused'] else root/'branches/actual_verification'
 assert result['status']=='PASS';identity=get(root/'identity.json');station=json.loads((R/'configs'/(ns['CONFIGS'][site]+'.json')).read_text())['station_code']
 stem=f'{site}_{method}_2023_original_vs_forecast_7_14';manifest=O/f'{stem}.json';inputs=[cp,original/'Weather.OUT',original/'PlantGro.OUT',original/'SoilWat.OUT',original/'MgmtEvent.OUT',assisted/'Weather.OUT',assisted/'PlantGro.OUT',assisted/'SoilWat.OUT',assisted/'MgmtEvent.OUT',Path(__file__)]
 key=hashlib.sha256(''.join(digest(p) for p in inputs).encode()).hexdigest()
 if manifest.exists() and get(manifest)['input_hash']==key and all((O/f'{stem}.{ext}').exists() for ext in ['png','pdf','svg']):
  rows.append(get(manifest));metrics.append(result);continue
 base=load_daily(original,site,method,'original',station);new=load_daily(assisted,site,method,'assisted',station)
 for arm,d in [('original',base),('assisted',new)]:
  assert abs(d.irrigation_executed_mm.sum()-result[f'{arm}_irrigation'])<1e-6;assert abs(d.nitrogen_executed_kg_ha.sum()-result[f'{arm}_nitrogen'])<1e-6;assert abs(d.grain_yield_kg_ha.iloc[-1]-result[f'{arm}_yield_kg_ha'])<=1.1
  csv=O/f'{site}_{method}_2023_{arm}_daily.csv';backup(csv);d.to_csv(csv,index=False)
 common=base[['date','rainfall_mm']].merge(new[['date','rainfall_mm']],on='date',suffixes=('_original','_assisted'));assert np.allclose(common.rainfall_mm_original,common.rainfall_mm_assisted)
 fig,axs=plt.subplots(2,1,figsize=(11,4.8),sharex=True);watermax=max(50,float(max(base.rainfall_mm.max(),new.rainfall_mm.max(),base.irrigation_executed_mm.max(),new.irrigation_executed_mm.max()))*1.12);nmax=max(135,float(max(base.nitrogen_executed_kg_ha.max(),new.nitrogen_executed_kg_ha.max()))*1.12)
 for k,(ax,d,arm,label) in enumerate(zip(axs,[base,new],['original','assisted'],['Original frozen policy','Original 7/14-day forecast-assisted'])):
  dates=pd.to_datetime(d.date);ax.bar(dates,d.rainfall_mm,color='#c1dbe8',width=.8);ax.vlines(dates,0,d.irrigation_executed_mm,color='#b43d31',lw=1.2);ax.set(ylabel='Water (mm)',ylim=(0,watermax));ax.grid(axis='y',alpha=.15)
  title=f'({chr(97+k)}) {label} | Y {result[f"{arm}_yield_kg_ha"]:.1f} kg/ha; I {result[f"{arm}_irrigation"]:g} mm; N {result[f"{arm}_nitrogen"]:g} kg/ha'
  ax.text(.012,.96,title,transform=ax.transAxes,va='top',fontsize=8.6,bbox=dict(facecolor='white',edgecolor='none',alpha=.88,pad=1.2))
  na=ax.twinx();na.vlines(dates,0,d.nitrogen_executed_kg_ha,color='#50722d',lw=1.1);na.set(ylabel='N (kg/ha)',ylim=(0,nmax));na.spines['right'].set_visible(True)
  sa=ax.twinx();sa.spines['right'].set_position(('outward',48));sa.spines['right'].set_visible(True);sa.plot(dates,d.water_stress_index_wspd,color='#15668b',lw=.9);sa.plot(dates,d.nitrogen_stress_index_nstd,color='#80548e',ls='--',lw=.9);sa.set(ylabel='Stress (WSPD/NSTD)',ylim=(0,1));sa.tick_params(labelsize=8)
 start=min(pd.to_datetime(base.date).min(),pd.to_datetime(new.date).min()).normalize();end=max(pd.to_datetime(base.date).max(),pd.to_datetime(new.date).max()).normalize();axs[-1].set_xticks(pd.date_range(start,end,freq='10D'));axs[-1].xaxis.set_major_formatter(md.DateFormatter('%m-%d'));plt.setp(axs[-1].get_xticklabels(),rotation=35,ha='right',fontsize=8)
 fig.suptitle(f'{site} | {method} | 2023 | seed {result["seed"]}, checkpoint {result["step"]}\nLight blue: rain   Red: irrigation   Green: N   Blue: water stress   Purple: N stress',fontsize=10.5)
 fig.subplots_adjust(left=.075,right=.81,bottom=.14,top=.85,hspace=.12)
 for ext in ['png','pdf','svg']:
  target=O/f'{stem}.{ext}';backup(target);fig.savefig(target,dpi=220)
 plt.close(fig)
 item=dict(site=site,method=method,year=2023,seed=result['seed'],checkpoint=result['step'],input_hash=key,png=f'{stem}.png',pdf=f'{stem}.pdf',svg=f'{stem}.svg',stress_source='Both arms: actual PlantGro.OUT WSPD/NSTD',actual_I_N_and_yield_checked=True,reused=result['reused'])
 backup(manifest);manifest.write_text(json.dumps(item,indent=2),encoding='utf-8');rows.append(item);metrics.append(result);print('PLOTTED',site,method,flush=True)
pd.DataFrame(rows).to_csv(O/'plot_manifest.csv',index=False);pd.DataFrame(metrics).to_csv(O/'paired_metrics_2023.csv',index=False)
audit=dict(status='COMPLETE' if len(rows)==20 else 'PARTIAL',completed_figures=len(rows),expected_figures=20,formats=['png','pdf','svg'],tick_days=10,actual_results_only=True,stress_definition_consistent=True);(O/'figure_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
page='<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="60"><title>2023逐日预报辅助对照</title><style>body{font:16px Arial;max-width:1250px;margin:25px auto;padding:0 20px}img{width:100%}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:7px}</style><h1>2023年：原模型与原版7/14天预报辅助</h1><p>已完成'+str(len(rows))+'/20张；每个年度组合完成后自动更新。共同天气、seed和checkpoint；未完成的组合不填0。两组均从实际完整回放提取WSPD/NSTD，避免不同胁迫定义混用。</p><p><a href="paired_metrics_2023.csv">实际指标CSV</a> · <a href="plot_manifest.csv">模型及图件清单</a></p>'
for site in ['HL','FQ','LC','SY','YC']:
 page+=f'<h2>{site}</h2>'
 for method in ['PPO','R3','A2C','DQN']:
  item=next((x for x in rows if x['site']==site and x['method']==method),None)
  if item:page+=f'<h3>{method}</h3><p><a href="{item["png"]}">PNG</a> · <a href="{item["pdf"]}">PDF</a> · <a href="{item["svg"]}">SVG</a></p><img loading="lazy" src="{item["png"]}" alt="{site} {method} 2023">'
  else:page+=f'<p>{method}：尚未完成</p>'
(O/'index.html').write_text(page,encoding='utf-8');print(audit)
