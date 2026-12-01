"""Read existing four-site candidates only; stdlib, streaming, no simulator."""
import csv, json, hashlib, statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/strategy_value_existing_20261104'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f: yield from csv.DictReader(f)
def write(name,rows):
    if rows:
        with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def num(r,*keys):
    for k in keys:
        if r.get(k,'')!='': return float(r[k])
    return None
def main():
    OUT.mkdir(exist_ok=False)
    manifest=[]; gaps=[]; pairs=[]; summaries=[]; weather=[]; management=[]
    def track(p):
        manifest.append(dict(path=p.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    screen=ROOT/'results/ppt_results_update_064/all_80_frozen_reference_screen.csv';track(screen)
    candidates=[r for r in read(screen) if r['site'] in ['SY','LC','HL','FQ'] and r['provisional_pass']=='True']
    write('candidate_registry.csv',candidates)
    for c in candidates:
        site,regime,seed=c['site'],c['regime'],int(c['seed'])
        ident=f'{site}_{regime}_seed{seed}'
        if c['source']: event=ROOT/c['source'].replace('\\','/')
        elif site=='SY' and regime=='augmented':
            event=ROOT/f'results/sylc_external_weather_060/five_scenario_archive/SY/seed_{seed:02d}/tables/046_06_sya_five_scenario_management_events.csv'
        else: gaps.append(dict(candidate=ident,issue='missing source'));continue
        table=event.with_name(event.name.replace('management_events','season_summary'))
        if not table.exists():table=event.with_name(event.name.replace('five_scenario_management_events','yearly_five_scenario_metrics'))
        daily=event.with_name(event.name.replace('management_events','daily'))
        if not table.exists():gaps.append(dict(candidate=ident,issue=f'missing seasonal table {table}'));continue
        track(table); rows=list(read(table))
        ppo=[r for r in rows if r['scenario'] in ['rl_candidate',f'ppo_seed_{seed}']]
        if len(ppo)!=10 or {int(float(r['year'])) for r in ppo}!=set(range(2014,2024)):
            gaps.append(dict(candidate=ident,issue=f'invalid PPO coverage {len(ppo)}'));continue
        for control in ['official_extension_expert','recorded_farmer_template']:
            local=[]
            for r in ppo:
                b=next((b for b in rows if b['year']==r['year'] and b['scenario']==control),None)
                if b is None:raise ValueError((ident,control,r['year']))
                y=num(r,'final_grain_kg_ha','grain_yield_kg_ha');i=num(r,'irrigation_mm','actual_irrigation_mm','total_irrigation_mm');n=num(r,'nitrogen_kg_ha','actual_nitrogen_kg_ha','total_n_kg_ha')
                by=num(b,'final_grain_kg_ha','grain_yield_kg_ha');bi=num(b,'irrigation_mm','actual_irrigation_mm','total_irrigation_mm');bn=num(b,'nitrogen_kg_ha','actual_nitrogen_kg_ha','total_n_kg_ha')
                v=dict(candidate=ident,site=site,regime=regime,seed=seed,year=int(float(r['year'])),control=control,Y=y,I=i,N=n,baseline_Y=by,baseline_I=bi,baseline_N=bn,delta_Y=y-by,saved_I=bi-i,saved_N=bn-n,yield_ratio=y/by if by else '',simultaneous_gain=y>=by and i<=bi and n<=bn)
                v['simultaneous_gain']=v['simultaneous_gain'] and by>0 and y>0
                pairs.append(v);local.append(v)
            avg=lambda k:statistics.mean(r[k] for r in local)
            summaries.append(dict(candidate=ident,control=control,Y=avg('Y'),I=avg('I'),N=avg('N'),delta_Y=avg('delta_Y'),yield_change_pct=100*avg('delta_Y')/avg('baseline_Y') if avg('baseline_Y') else '',saved_I=avg('saved_I'),saved_I_pct=100*avg('saved_I')/avg('baseline_I') if avg('baseline_I') else '',saved_N=avg('saved_N'),saved_N_pct=100*avg('saved_N')/avg('baseline_N') if avg('baseline_N') else '',years_yield_95=sum(r['yield_ratio']!='' and r['yield_ratio']>=.95 for r in local),years_simultaneous_gain=sum(r['simultaneous_gain'] for r in local),mean_yield_floor_95=avg('Y')>=.95*avg('baseline_Y'),inputs_not_increased=avg('I')<=avg('baseline_I') and avg('N')<=avg('baseline_N')))
        if event.exists():
            track(event); er=list(read(event))
            for year in range(2014,2024):
                e=[r for r in er if r['scenario'] in ['rl_candidate',f'ppo_seed_{seed}'] and int(float(r['year']))==year]
                schedule=[dict(day=num(r,'das','dap'),I=num(r,'irrigation_executed_mm'),N=num(r,'nitrogen_executed_kg_ha')) for r in e if (num(r,'irrigation_executed_mm') or 0)>0 or (num(r,'nitrogen_executed_kg_ha') or 0)>0]
                management.append(dict(candidate=ident,year=year,schedule=json.dumps(schedule),I_events=sum((x['I'] or 0)>0 for x in schedule),N_events=sum((x['N'] or 0)>0 for x in schedule)))
        if daily.exists():
            track(daily); groups={}
            for r in read(daily):
                if r['scenario'] not in ['rl_candidate',f'ppo_seed_{seed}']:continue
                year=int(float(r['year']));g=groups.setdefault(year,dict(days=0,rain=0,tmean_sum=0,dry_run=0,max_dry=0,water=[],nitrogen=[]))
                rain=num(r,'rainfall_mm');hi=num(r,'tmax_c');lo=num(r,'tmin_c')
                if None in [rain,hi,lo]:continue
                g['days']+=1;g['rain']+=rain;g['tmean_sum']+=(hi+lo)/2;g['dry_run']=g['dry_run']+1 if rain<1 else 0;g['max_dry']=max(g['max_dry'],g['dry_run'])
                for dest,keys in [('water',('water_stress_index_wspd','water_stress')),('nitrogen',('nitrogen_stress_index_nstd','nitrogen_stress'))]:
                    v=num(r,*keys)
                    if v is not None:g[dest].append(v)
            for year,g in groups.items():
                weather.append(dict(candidate=ident,year=year,observed_days=g['days'],rain_mm=g['rain'],mean_temp_c=g['tmean_sum']/g['days'],max_consecutive_rain_lt1mm_days=g['max_dry'],mean_water_stress_raw=statistics.mean(g['water']) if g['water'] else '',mean_N_stress_raw=statistics.mean(g['nitrogen']) if g['nitrogen'] else ''))
    for name,data in [('yearly_paired.csv',pairs),('candidate_value_summary.csv',summaries),('management_schedules.csv',management),('weather_observed_window.csv',weather),('gaps.csv',gaps),('source_manifest.csv',manifest)]:write(name,data)
    report=['# 四站现有策略农业价值分析（探索性）','', '仅复用已有结果，不调用gym-DSSAT。2014–2023全部年份保留，候选沿用064筛选，不代表全局最优。SY seed6为用户指定节资主案例；其他候选保留，未根据最高单指标拼接策略。','', '## 相对专家方案','', '|候选|产量变化%|节灌溉%|减氮%|逐年保产95%|同时不减产且水氮不增|','|---|---:|---:|---:|---:|---:|']
    for r in summaries:
        if r['control']=='official_extension_expert':report.append(f"|{r['candidate']}|{r['yield_change_pct']:.2f}|{r['saved_I_pct']:.2f}|{r['saved_N_pct']:.2f}|{r['years_yield_95']}/10|{r['years_simultaneous_gain']}/10|")
    report+=['','## 方法与边界','差值按同站同年配对，百分比为总差/对照总量；分母为零留空。保产95%仅描述阈值，不是非劣效检验。均值保产与逐年保产分别报告。负节省原样保留。','旧筛选阈值为事后探索性阈值，不能充当独立验证；未通过筛选的策略未从原记录删除。天气增强及预报组不自动视作同一合同；本表仅沿用历史/增强已通过候选，预报候选尚未纳入统一审计，不能声称四站最终最优已确定。','weather_observed_window.csv仅为各策略现有逐日日志覆盖窗口；不同收获日期导致窗口不一致，不能直接解释为共同生长季天气差异。连续无雨定义为日雨量<1mm。关键生育阶段尚未由物候字段确认。原始胁迫字段来源和量纲可能不同，禁止跨站直接排名。','FQ旧记录有2018天气异常/全情景零产问题；所有年份保留，须核查所用包是否修正后才能定稿。HL自动管理旧对照有修正记录，本轮只比较Expert与Recorded，未使用Auto。','同站10年且策略事后选择，只支持描述性关联，不能宣称天气因果效应或独立泛化。固定剂量/近固定时间表亦可有管理价值，但不能直接称天气响应。','YC作为后续重点优化对象；本轮不启动训练、模拟或DQN。','',f'缺口记录数：{len(gaps)}。输出完整配对、管理序列、天气窗口与源文件SHA256。']
    (OUT/'README_zh.md').write_text('\n'.join(report),encoding='utf-8')
    print(json.dumps(dict(candidates=len(candidates),paired_rows=len(pairs),summaries=len(summaries),weather_rows=len(weather),gaps=gaps),ensure_ascii=False))
if __name__=='__main__':main()
