"""Frozen 231-style gallery from saved outputs only. Never imports a simulator."""
import ast,csv,json,hashlib
from pathlib import Path
from datetime import datetime,timedelta
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'results/weather_ppo_manual/joint_ppo_trial01'
OUT=ROOT/'results/weather_ppo_joint_five_scenario_gallery_20261105'
SOURCE=ROOT/'src/053_lca_lowIC_site_transfer/run_053_03_lca_lowIC_five_scenario_figures.py'
def parse(path):
    rows=[];header=None
    for line in path.read_text(errors='replace').splitlines():
        if line.startswith('@YEAR'):header=line[1:].split();rows=[]
        elif header and line.strip() and line.split()[0].isdigit():
            values=line.split()
            if len(values)==len(header):rows.append(dict(zip(header,values)))
    return pd.DataFrame(rows).apply(pd.to_numeric)
def main():
    OUT.mkdir(exist_ok=True);sources={};statuses=[]
    def track(p):sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    track(SOURCE)
    tree=ast.parse(SOURCE.read_text(encoding="utf-8-sig"));selected=[]
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ['SCENARIOS','LABELS','COLORS','STYLES'] for t in node.targets):selected.append(node)
        if isinstance(node,ast.FunctionDef) and node.name in ['plot_year','draw_grouped']:selected.append(node)
    ns=dict(np=np,pd=pd,plt=plt,Path=Path);exec(compile(ast.Module(body=selected,type_ignores=[]),str(SOURCE),'exec'),ns)
    ns['LABELS']['rl_candidate']='PPO joint: augmentation + perfect forecast'
    ns['LABELS']['dssat_auto_external_n']='DSSAT auto (saved control)'
    control_summary=ROOT/'results/forecast_five_scenario_120_corrected_HL_20261027/all_five_sites_seed_year_scenario.csv';track(control_summary)
    all_summary=pd.read_csv(control_summary,keep_default_na=False,na_values=[""]);all_summary['scenario']=all_summary.scenario.replace({'dssat_auto':'dssat_auto_external_n'})
    for site in ['SY','HL','LC','FQ','YC']:
        dest=OUT/site;dest.mkdir(exist_ok=True);ev=RUN/f'runs/{site}/joint/seed0/formal/evaluation';season=ev/'yearly_results.csv'
        if not season.exists():
            statuses.append(dict(site=site,status='pending_no_completed_evaluation',figures=0));(dest/'PENDING.md').write_text('尚无完整十年评价，本目录暂不生成结果图。',encoding='utf-8');continue
        assert json.loads((ev/'result.json').read_text())['status']=='completed'
        track(season);s=pd.read_csv(season);assert len(s)==10
        figures=dest/'figures';tables=dest/'tables';figures.mkdir(exist_ok=True);tables.mkdir(exist_ok=True)
        if site in ['SY','LC']:
            base=ROOT/f'results/sy_lc_8seed_extension_231/five_scenario_figures_v2/{site}/seed_01/tables'
            daily_path=next(base.glob('*five_scenario_daily.csv'))
        else:daily_path=ROOT/f'results/forecast_five_scenario_120_corrected_HL_20261027/{site}/seed_00/tables/five_scenario_daily.csv'
        track(daily_path);base=pd.read_csv(daily_path,keep_default_na=False,na_values=[""]);base['scenario']=base.scenario.replace({'dssat_auto':'dssat_auto_external_n'});base=base[base.scenario.isin(ns['SCENARIOS'][:-1])].copy()
        base=base.rename(columns={'water_stress':'water_stress_index_wspd','nitrogen_stress':'nitrogen_stress_index_nstd','common_cumulative_reward':'unified_cumulative_reward'})
        chunks=[base];audits=[]
        for year in range(2014,2024):
            plant_path=ev/f'{year}_PlantGro.OUT';soil_path=ev/f'{year}_SoilWat.OUT';action_path=ev/f'{year}_steps.jsonl'
            for p in [plant_path,soil_path,action_path]:track(p)
            plant=parse(plant_path);soil=parse(soil_path)
            assert not plant.empty and not soil.empty
            d=plant[['YEAR','DOY','DAP','GWAD','CWAD','WSPD','NSTD']].merge(soil[['YEAR','DOY','SWTD']],on=['YEAR','DOY'],how='outer',validate='one_to_one').sort_values('DOY')
            d=d.rename(columns={'DOY':'doy','DAP':'dap','GWAD':'grain_yield_kg_ha','CWAD':'biomass_kg_ha','WSPD':'water_stress_index_wspd','NSTD':'nitrogen_stress_index_nstd','SWTD':'soil_water_mm'})
            planting_doy=float(plant.loc[plant.DAP.eq(0),'DOY'].iloc[0]);d['dap']=d['dap'].fillna(d['doy']-planting_doy);d['grain_yield_kg_ha']=d['grain_yield_kg_ha'].fillna(0);d['biomass_kg_ha']=d['biomass_kg_ha'].fillna(0)
            d['date']=[(datetime(int(y),1,1)+timedelta(days=int(day)-1)).strftime('%Y-%m-%d') for y,day in zip(d.YEAR,d.doy)]
            actions=[json.loads(x) for x in action_path.read_text().splitlines() if x.strip()];ad={a['date']:a for a in actions}
            d['irrigation_executed_mm']=[ad.get(day,{}).get('I',0) for day in d.date];d['nitrogen_executed_kg_ha']=[ad.get(day,{}).get('N',0) for day in d.date]
            d['unified_cumulative_reward']=.158*d.grain_yield_kg_ha-1.1*d.irrigation_executed_mm.cumsum()-1.58*d.nitrogen_executed_kg_ha.cumsum()
            d['year']=year;d['scenario']='rl_candidate';d['site']=site
            expected=s[s.year.eq(year)].iloc[0]
            assert abs(d.grain_yield_kg_ha.iloc[-1]-expected.yield_kg_ha)<1
            assert abs(d.irrigation_executed_mm.sum()-expected.irrigation_mm)<.1
            assert abs(d.nitrogen_executed_kg_ha.sum()-expected.nitrogen_kg_ha)<.1
            chunks.append(d);audits.append(dict(year=year,yield_closure=True,I_N_closure=True,plant_rows=len(d)))
        daily=pd.concat(chunks,ignore_index=True)
        # Shared score is a display metric, never the training return.
        for (_,scenario),idx in daily.groupby(['year','scenario']).groups.items():
            g=daily.loc[idx].sort_values('dap');daily.loc[g.index,'unified_cumulative_reward']=.158*g.grain_yield_kg_ha-1.1*g.irrigation_executed_mm.cumsum()-1.58*g.nitrogen_executed_kg_ha.cumsum()
        controls=all_summary[(all_summary.site==site)&(all_summary.seed==0)&all_summary.scenario.isin(ns['SCENARIOS'][:-1])].copy();assert len(controls)==40
        joint=s.rename(columns={'yield_kg_ha':'grain_yield_kg_ha','irrigation_mm':'actual_irrigation_mm','nitrogen_kg_ha':'actual_nitrogen_kg_ha','PFP_N':'PFP_N_kg_kg'}).copy();joint['scenario']='rl_candidate'
        combined=pd.concat([controls,joint],ignore_index=True)
        combined['unified_reward']=.158*combined.grain_yield_kg_ha-1.1*combined.actual_irrigation_mm-1.58*combined.actual_nitrogen_kg_ha
        daily.to_csv(tables/f'{site}_five_scenario_daily.csv',index=False)
        combined.to_csv(tables/f'{site}_five_scenario_season_summary.csv',index=False)
        daily[(daily.irrigation_executed_mm>0)|(daily.nitrogen_executed_kg_ha>0)].to_csv(tables/f'{site}_five_scenario_management_events.csv',index=False)
        # Reuse original plotting functions, replacing only site title/file prefix.
        code=ast.get_source_segment(SOURCE.read_text(encoding="utf-8-sig"),next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='plot_year'))
        exec(code.replace('LCA{year}',site+'{year} joint seed0').replace('053_03_lca',site+'_joint'),ns)
        for year in range(2014,2024):ns['plot_year'](daily[daily.year.eq(year)],year,figures)
        ns['draw_grouped'](combined,list(range(2014,2024)),['grain_yield_kg_ha','WP_ET_kg_m3','PFP_N_kg_kg'],figures/f'{site}_five_scenario_metrics.png')
        ns['draw_grouped'](combined,list(range(2014,2024)),['actual_irrigation_mm','actual_nitrogen_kg_ha','unified_reward'],figures/f'{site}_five_scenario_management.png')
        count=len(list(figures.glob('*.png')));assert count==12
        (dest/'audit.json').write_text(json.dumps(dict(site=site,figures=count,years=audits,limitations=['Frozen conventional daily controls reused; input/weather equivalence not fully audited','WSPD/NSTD from saved outputs; common score is not training reward','Last DSSAT output block used; no simulation or replay']),indent=2))
        statuses.append(dict(site=site,status='completed_exploratory',figures=count))
        print(site,count,flush=True)
    (OUT/'source_sha256.json').write_text(json.dumps(sources,indent=2))
    (OUT/'status.json').write_text(json.dumps(statuses,indent=2))
    (OUT/'README_zh.md').write_text('# 本轮天气增强＋理想天气预报：五站图集\n\n固定定位目录。每个已完成站点：figures内10张逐年八面板过程图、指标汇总及管理汇总各1张；tables保存绘图数据。\n\n'+'\n'.join(f"- {x['site']}: {x['status']}，{x['figures']}张" for x in statuses)+'\n\n四对照复用原结果，合同/天气一致性未完全核验，当前为探索性图包。PFP_N在N=0时未定义。统一展示分数不是训练奖励。未调用gym-DSSAT。',encoding='utf-8')
    links=''.join(f'<h2>{x["site"]}</h2><p>{x["status"]}</p>'+''.join(f'<p><a href="{p.relative_to(OUT).as_posix()}">{p.name}</a></p>' for p in sorted((OUT/x['site']).glob('figures/*.png'))) for x in statuses)
    (OUT/'index.html').write_text('<meta charset="utf-8"><title>联合版五站图集</title><h1>天气增强＋预报 五情景套图</h1>'+links,encoding='utf-8')
if __name__=='__main__':main()






