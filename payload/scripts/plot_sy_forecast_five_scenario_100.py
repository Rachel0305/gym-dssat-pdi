from pathlib import Path
import sys,json,hashlib,time,traceback,os
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/sy_forecast_five_scenario_figures_100_20261023'
for p in [ROOT/'src',ROOT/'src/053_lca_lowIC_site_transfer']:sys.path.insert(0,str(p))
import pandas as pd,numpy as np,psutil
import build_sya_configured_five_scenario_daily_plots_046_06 as plot
import run_053_03_lca_lowIC_five_scenario_figures as grouped
plot.LABELS['rl_candidate']='PPO + perfect 7-day summary';grouped.LABELS['rl_candidate']=plot.LABELS['rl_candidate']
FROZEN=ROOT/'benchmark_results/046_06_sya_originIC_046_10_sya_originIC_expanded_action_maskableppo_five_scenario_daily_ckpt100000/tables'
sources={}
def sha(p):
 h=hashlib.sha256(p.read_bytes()).hexdigest();sources[str(p.relative_to(ROOT))]=h;return h
OUT.mkdir(exist_ok=False);start=time.monotonic();audits=[]
try:
 dp=FROZEN/'046_06_sya_five_scenario_daily.csv';sp=FROZEN/'046_06_sya_five_scenario_season_summary.csv';sha(dp);sha(sp)
 frozen=pd.read_csv(dp,keep_default_na=False);summary=pd.read_csv(sp,keep_default_na=False).rename(columns={'final_grain_kg_ha':'grain_yield_kg_ha','final_biomass_kg_ha':'biomass_kg_ha','irrigation_mm':'actual_irrigation_mm','nitrogen_kg_ha':'actual_nitrogen_kg_ha'})
 frozen=frozen[~frozen.scenario.eq('rl_candidate')];summary=summary[~summary.scenario.eq('rl_candidate')]
 for seed in range(8):
  dest=OUT/f'seed_{seed:02d}';fig=dest/'figures';tab=dest/'tables';fig.mkdir(parents=True);tab.mkdir();days=[];srows=[];checks=[]
  run=ROOT/'results/sy_forecast_seed0_100k_091_20261022' if seed==0 else ROOT/f'results/sy_forecast_seeds1_7_095_20261022/seed{seed}'
  for year in range(2014,2024):
   snap=run/f'eval_100000_{year}_snapshot/dssat';p=run/f'eval_100000_{year}_summary.json';sha(p);expected=json.loads(p.read_text())
   for name in ['Weather.OUT','PlantGro.OUT','SoilWat.OUT','MgmtEvent.OUT','Summary.OUT']:sha(snap/name)
   day=plot.daily_from_snapshot(snap,year,'rl_candidate');metrics=plot.baseline.metrics_from_snapshot(snap,expected['yield_kg_ha'])
   assert abs(float(day.grain_yield_kg_ha.iloc[-1])-expected['yield_kg_ha'])<=1
   for col,key in [('irrigation_executed_mm','I'),('nitrogen_executed_kg_ha','N')]:assert abs(day[col].sum()-expected[key])<1e-5
   assert abs(metrics['actual_irrigation_mm']-expected['I'])<1e-5 and abs(metrics['actual_nitrogen_kg_ha']-expected['N'])<1e-5
   tracep=run/f'eval_100000_{year}_steps.jsonl';sha(tracep);trace=[json.loads(x) for x in tracep.read_text().splitlines()]
   for r in trace:
    if r['I'] or r['N']:
     event=day[pd.to_datetime(day.date).eq(pd.Timestamp(r['date']))]
     assert len(event)==1,('missing action date',seed,year,r['date'])
     assert abs(event.irrigation_executed_mm.iloc[0]-r['I'])<1e-5 and abs(event.nitrogen_executed_kg_ha.iloc[0]-r['N'])<1e-5
   base=frozen[frozen.year.eq(year)].copy();base['date']=pd.to_datetime(base.date)
   weather=base[base.scenario.eq('null')][['date','rainfall_mm','tmax_c','tmin_c']].merge(day[['date','rainfall_mm','tmax_c','tmin_c']],on='date',suffixes=('_base','_forecast'))
   assert len(weather)>50
   assert all(np.allclose(weather[k+'_base'],weather[k+'_forecast'],atol=.11,rtol=0) for k in ['rainfall_mm','tmax_c','tmin_c']),('weather differs',year)
   merged=plot.add_unified_reward(pd.concat([base,day],ignore_index=True));plot.plot_year(merged,year,fig);days.append(merged)
   row=dict(year=year,scenario='rl_candidate',grain_yield_kg_ha=expected['yield_kg_ha'],biomass_kg_ha=float(day.biomass_kg_ha.iloc[-1]),**metrics,unified_reward=float(merged[merged.scenario.eq('rl_candidate')].unified_cumulative_reward.iloc[-1]))
   srows+=summary[summary.year.eq(year)].to_dict('records')+[row]
   checks.append(dict(year=year,passed=True,action_dates_and_doses_match=True,weather_overlap_days=len(weather),source_snapshot=str(snap.relative_to(ROOT))))
   print(f'seed{seed} year{year} plotted and verified',flush=True)
   assert psutil.Process().memory_info().rss<900*1024**2 and time.monotonic()-start<1800
  daily=pd.concat(days,ignore_index=True);ss=pd.DataFrame(srows)
  for c in ['grain_yield_kg_ha','WP_ET_kg_m3','PFP_N_kg_kg','actual_irrigation_mm','actual_nitrogen_kg_ha','unified_reward']:ss[c]=pd.to_numeric(ss[c],errors='coerce')
  daily.to_csv(tab/'five_scenario_daily.csv',index=False);ss.to_csv(tab/'five_scenario_season_summary.csv',index=False)
  daily[daily.irrigation_executed_mm.gt(0)|daily.nitrogen_executed_kg_ha.gt(0)].to_csv(tab/'five_scenario_management_events.csv',index=False)
  grouped.draw_grouped(ss,list(range(2014,2024)),['grain_yield_kg_ha','WP_ET_kg_m3','PFP_N_kg_kg'],fig/'five_scenario_metrics.png')
  grouped.draw_grouped(ss,list(range(2014,2024)),['actual_irrigation_mm','actual_nitrogen_kg_ha','unified_reward'],fig/'five_scenario_management.png')
  (dest/'audit.json').write_text(json.dumps(dict(seed=seed,checkpoint=100000,figure_count=len(list(fig.glob('*.png'))),checks=checks),indent=2));audits+=checks
 (OUT/'source_sha256.json').write_text(json.dumps(sources,indent=2))
 assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in sources.items())
 (OUT/'result.json').write_text(json.dumps(dict(status='completed',seeds=8,yearly_figures=80,total_figures=96,verified_years=len(audits),new_simulations=0,sources_unchanged=True),indent=2))
 (OUT/'README_zh.md').write_text('SY预报版100K五措施结果包：每seed十张逐年过程图、指标与管理汇总各一张。四组冻结对照来自SY本站原五措施包；第五组为该seed预报PPO，不混入原无预报PPO。措施日期剂量与逐步记录及MgmtEvent核对，水氮累计及原评估核对，WP_ET读取同一快照Summary.OUT。统一奖励是图示公共公式，不是PPO原训练奖励或经济净收益。原文件不变，无新增模拟。\n',encoding='utf-8')
except BaseException:
 (OUT/'FAILED.json').write_text(json.dumps(dict(traceback=traceback.format_exc()),indent=2));raise
