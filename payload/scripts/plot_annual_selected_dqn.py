from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
R=Path(__file__).resolve().parents[1]
root=R/'results/five_site_selected_policy_comparison'
template=root/'annual_site_panels_case_overlap_yc_sac_final'
out=root/'annual_site_panels_case_overlap_dqn_20261126';out.mkdir(exist_ok=True)
chosen=pd.read_csv(R/'results/dqn_2023_case_selection_20261126/proposed_selected.csv')
rows=[];audit=[]
def summary(path,y,i,n):
 import sys
 sys.path.insert(0,str(R/'src'))
 from calculate_five_site_wue_nue_from_summary_019_10 import parse_summary_out
 matches=[]
 for d in parse_summary_out(path):
  if all(d.get(k) is not None for k in ['HWAM','IRCM','NICM','ETCP']):
   delta=[abs(float(d[k])-v) for k,v in [('HWAM',y),('IRCM',i),('NICM',n)]]
   if max(delta)<=1.1:matches.append((d,delta))
 assert matches,(path,y,i,n)
 d,delta=matches[-1];assert float(d['ETCP'])>0
 return float(d['ETCP']),delta
 lines=path.read_text(encoding='latin-1').splitlines()
 header=None;matches=[]
 for line in lines:
  if line.startswith('@') and 'HWAM' in line:header=line.lstrip('@').split()
  elif header and line.strip() and line.strip()[0].isdigit():
   vals=line.split()
   if len(vals)!=len(header):continue
   d=dict(zip(header,vals))
   if all(k in d for k in ['HWAM','IRCM','NICM','ETCP']):
    delta=[abs(float(d[k])-v) for k,v in [('HWAM',y),('IRCM',i),('NICM',n)]]
    if max(delta)<=1.1:matches.append((d,delta))
 assert matches,(path,y,i,n)
 d,delta=matches[-1];assert float(d['ETCP'])>0
 return float(d['ETCP']),delta
for r in chosen.itertuples():
 dest=R/r.source
 seasons=pd.read_csv(dest/'tables/season_summary.csv',keep_default_na=False)
 for s in seasons[seasons.scenario.eq('rl_candidate')].itertuples():
  y=int(s.year);et,delta=summary(dest/'snapshots'/str(y)/'Summary.OUT',s.yield_kg_ha,s.irrigation_mm,s.nitrogen_kg_ha)
  row=dict(site=r.site,method='DQN',year=y,seed=r.seed,step=r.checkpoint,case_year=2023,yield_kg_ha=s.yield_kg_ha,irrigation_mm=s.irrigation_mm,nitrogen_kg_ha=s.nitrogen_kg_ha,WP_ET_kg_m3=s.yield_kg_ha/(10*et),PFP_N=s.yield_kg_ha/s.nitrogen_kg_ha if s.nitrogen_kg_ha>0 else np.nan)
  if r.site=='FQ' and y==2018:
   for k in ['yield_kg_ha','irrigation_mm','nitrogen_kg_ha','WP_ET_kg_m3','PFP_N']:row[k]=np.nan
  rows.append(row);audit.append(dict(site=r.site,year=y,ETCP_mm=et,match_max_difference=max(delta),source=str((dest/'snapshots'/str(y)/'Summary.OUT').relative_to(R)),excluded_weather_mismatch=r.site=='FQ' and y==2018))
old=pd.read_csv(template/'annual_case_policy_metrics.csv')
means=pd.concat([old[~old.method.eq('SAC')],pd.DataFrame(rows)],ignore_index=True)
assert len(means)==250 and not means.duplicated(['site','method','year']).any()
means.to_csv(out/'annual_case_policy_metrics.csv',index=False)
pd.DataFrame(audit).to_csv(out/'dqn_efficiency_provenance.csv',index=False)
chosen.to_csv(out/'dqn_checkpoint_selection.csv',index=False)
means['policies']=1;means['PFP_N_valid']=means.PFP_N.notna().astype(int)
cols=['yield_kg_ha','irrigation_mm','nitrogen_kg_ha','WP_ET_kg_m3','PFP_N']
climate=pd.read_csv(root/'annual_site_panels_multiseed_expert_gray/all_sites_annual_climate.csv')
src=(R/'scripts/plot_annual_site_multiseed.py').read_text(encoding='utf-8-sig')
plot=src[src.index('labels='):]
plot=plot.replace('PPO Top 8','PPO').replace('"SAC"','"DQN"')
plot=plot.replace('Annual means across selected policy runs','Annual outcomes of case-study policies')
plot=plot.replace('zip(axes.flat,cols,labels)','zip(list(axes.flat)[1:],cols,labels)').replace('chr(97+ix)','chr(98+ix)').replace('ax=axes.flat[5]','ax=axes.flat[0]').replace('"(f)"','"(a)"')
plot=plot.replace(' fig.legend(*axes.flat[0].get_legend_handles_labels(),',' handles, legend_labels = axes.flat[1].get_legend_handles_labels()\n by_label=dict(zip(legend_labels,handles))\n order=["R3","PPO","A2C","DQN","Expert"]\n fig.legend([by_label[x] for x in order],order,')
plot=plot.replace('ncol=5,frameon=False)','ncol=5,frameon=False,fontsize=13)')
plot=plot.replace('PFP_N uses positive-N seeds; crosses below the axis indicate all seeds applied zero N.','Gray guide: 2023. ×: zero N. FQ 2018 DQN omitted: corrected-weather replay unavailable.')
plot=plot.replace('note,fontsize=9','note,fontsize=10')
plot=plot.replace(' fig.suptitle(', ' for ax in axes.flat[1:]:\n  ax.axvline(2023,color="#AAB1B8",lw=1,alpha=.6,zorder=0)\n fig.suptitle(')
plot=plot.replace('fig.tight_layout(rect=(0,.07,1,.9))','fig.subplots_adjust(left=.09,right=.96,bottom=.10,top=.88,wspace=.40,hspace=.20)')
plot=plot.replace('_annual_multiseed.png','_annual_case_checkpoints.png')
exec(plot)
(out/'试验记录.md').write_text('沿用 annual_site_panels_case_overlap_yc_sac_final 的非SAC指标，仅将SAC替换为2023单年面板同一组DQN。WP_ET使用逐季匹配产量、水、氮的Summary.OUT ETCP；零氮PFP_N留空。FQ2018原DQN天气有已知异常，与模板修正天气不同，因此DQN该年五指标留空，不以异常零产量比较。其他算法和Expert保留模板数据。模型步数及ETCP来源见CSV。',encoding='utf-8')
print('DONE',out)
