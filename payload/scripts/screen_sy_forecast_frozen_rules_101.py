from pathlib import Path
import csv,json,statistics,hashlib
root=Path.cwd();out=root/'results/sy_forecast_candidate_screen_101_20261023';out.mkdir(exist_ok=False)
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
fig=root/'results/sy_forecast_five_scenario_figures_100_20261023';base=read(fig/'seed_00/tables/five_scenario_season_summary.csv')
means={s:{k:statistics.mean(float(r[k]) for r in base if r['scenario']==s) for k in ['grain_yield_kg_ha','actual_irrigation_mm','actual_nitrogen_kg_ha']} for s in ['recorded_farmer_template','dssat_auto_external_n','official_extension_expert']}
best=max(v['grain_yield_kg_ha'] for v in means.values());e=means['official_extension_expert'];ei=e['actual_irrigation_mm'];en=e['actual_nitrogen_kg_ha']
events=read(fig/'seed_00/tables/five_scenario_management_events.csv');ec=sum(r['scenario']=='official_extension_expert' and float(r['irrigation_executed_mm'])>0 for r in events)/10
seedmeans=read(root/'results/sy_forecast_seeds1_7_095_20261022/main100k_seed_means.csv');anchor=next(r for r in seedmeans if r['seed']=='0');ay=float(anchor['baseline_yield']);ai=float(anchor['baseline_I']);an=float(anchor['baseline_N']);rows=[]
for seed in range(8):
 r=next(r for r in seedmeans if int(r['seed'])==seed);y=float(r['forecast_yield']);i=float(r['forecast_I']);n=float(r['forecast_N'])
 ev=[r for r in read(fig/f'seed_{seed:02d}/tables/five_scenario_management_events.csv') if r['scenario']=='rl_candidate'];ir=[r for r in ev if float(r['irrigation_executed_mm'])>0];share=sum(float(r['irrigation_executed_mm'])<=15 for r in ir)/len(ir) if ir else 0
 signatures=[]
 for year in range(2014,2024):
  q=sorted((round(float(r['dap']),3),round(float(r['irrigation_executed_mm']),3),round(float(r['nitrogen_executed_kg_ha']),3)) for r in ev if int(r['year'])==year);signatures.append(tuple(q))
 distinct=len(set(signatures));freq=len(ir)/10;cap=i<=1.1*ei and n<=1.1*en;top=y>=best and cap and (i<ei or n<en);save=y>=.95*best and cap and (i<=.9*ei or n<=.9*en);op=freq<=1.5*ec and share<=2/3;temp=distinct>=2;material=y>=ay or i<=.9*ai or n<=.9*an
 rows.append(dict(seed=seed,yield_kg_ha=y,I=i,N=n,route='top_yield' if top else 'conservation' if save else 'none',irrigation_events_per_year=freq,small_fraction=share,distinct_sequences=distinct,operation_gate=op,temporal_gate=temp,anchor_gate=material,passed=bool((top or save) and op and temp and material)))
with (out/'seed_screen.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
result=dict(rule='233 frozen rules matching supplied image; not083',best_conventional_yield=best,yield_floor=.95*best,expert_I=ei,expert_N=en,expert_events=ec,anchor_Y=ay,anchor_I=ai,anchor_N=an,selected=[r['seed'] for r in rows if r['passed']],rows=rows)
(out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
