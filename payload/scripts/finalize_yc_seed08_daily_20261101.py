"""Select the final appended DSSAT run for seed8 plots; retain raw snapshots."""
from pathlib import Path
import sys,shutil,json
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'src/055_yca_lowIC_site_transfer')]
import run_055_03_yca_lowIC_five_scenario_figures as plot
OUT=ROOT/'2V02/deliverables/YC/historical/seed_08'
backup=ROOT/'backups/yc_seed08_first_daily_parse_20261101';shutil.copytree(OUT/'figures',backup/'figures');shutil.copytree(OUT/'tables',backup/'tables')
base=ROOT/'benchmark_results/055_03_yca_lowIC_055_00_yca_lowIC_expanded_action_maskableppo_auto_nstd050_minimal_five_scenario_figures_ckpt100000/tables'
scenarios=['null','recorded_farmer_template','dssat_auto_external_n','official_extension_expert']
bd=pd.read_csv(base/'055_03_yca_five_scenario_daily.csv',keep_default_na=False);frames=[bd[bd.scenario.isin(scenarios)]];audit=[]
for year in range(2014,2024):
 source=OUT/'snapshots'/str(year);target=OUT/'parsed_final_run'/str(year);target.mkdir(parents=True,exist_ok=False)
 for name in ['Weather.OUT','PlantGro.OUT','SoilWat.OUT','MgmtEvent.OUT']:
  lines=(source/name).read_text(encoding='latin-1').splitlines();indices=[i for i,l in enumerate(lines) if l.lstrip().startswith('@')];start=indices[-1]
  (target/name).write_text('\n'.join(lines[start:])+'\n',encoding='latin-1')
 d=plot.daily_from_snapshot(target,year,'rl_candidate').sort_values(['das','doy']).reset_index(drop=True)
 # The pre-sowing days have no PlantGro row; use the explicit DAP=0 event value there.
 events=plot.parse_management_events(target/'MgmtEvent.OUT')
 for _,e in events.iterrows():d.loc[d.doy.eq(e.doy),'dap']=e.dap
 assert not d.duplicated(['doy','das']).any()
 expected=pd.read_csv(OUT/'tables/replay_closure.csv').set_index('year').loc[year,'replay_yield'];assert abs(float(d.grain_yield_kg_ha.iloc[-1])-expected)<=1
 assert d.irrigation_executed_mm.sum()==45 and d.nitrogen_executed_kg_ha.sum()==80
 frames.append(d)
 I=events[events.operation.str.startswith('irrig')].sort_values('doy');N=events[events.operation.str.startswith('fert')].sort_values('doy')
 audit.append(dict(year=year,irrigation_dap=I.dap.tolist(),irrigation_doses=I.amount.tolist(),nitrogen_dap=N.dap.tolist(),nitrogen_doses=N.amount.tolist(),minimum_i_gap=I.doy.diff().min(),minimum_n_gap=N.doy.diff().min()))
combined=plot.add_unified_reward(pd.concat(frames,ignore_index=True));combined.to_csv(OUT/'tables/five_scenario_daily.csv',index=False)
combined[(combined.irrigation_executed_mm>0)|(combined.nitrogen_executed_kg_ha>0)].to_csv(OUT/'tables/five_scenario_management_events.csv',index=False)
pd.DataFrame(audit).to_csv(OUT/'tables/management_timing_audit.csv',index=False)
plot.LABELS['rl_candidate']='Historical PPO seed 8'
for year in range(2014,2024):
 old=plot.plot_year(combined[combined.year==year],year,OUT/'figures');old.replace(old.with_name(f'YC_seed08_{year}_five_scenario_daily.png'))
(OUT/'final_run_parse_note.md').write_text('原始DSSAT快照包含初始化/重复运行追加块。通用parser按日期去重后仍留下较长旧运行尾部，导致2014年行序及DAP错误。本次仅在派生parsed_final_run目录读取最后一个表头后的日表/管理事件，核对最终产量与水氮总量；原始snapshots保留。四基线沿用既有已归档图表数据。首版图表和表格备份至backups/yc_seed08_first_daily_parse_20261101。最终事件均为DSSAT记录DAP0施I45/N40，DAP8施N40；DAP0对应播种前的模拟起始日，不能误写成季末操作。',encoding='utf-8')
print('Final-run daily parsing and all 10 figures completed')
