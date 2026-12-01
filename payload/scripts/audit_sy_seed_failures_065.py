"""Read-only, streaming SY seed attribution. No simulation or training imports."""
from pathlib import Path
import csv, json, hashlib, statistics, collections

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/sy_seed_failure_attribution_065_20261028'
SOURCES = {}
GAPS = []

def track(p):
    p = Path(p)
    if not p.is_absolute(): p = ROOT / p
    if not p.is_file():
        GAPS.append(str(p.relative_to(ROOT)))
        return None
    key = str(p.relative_to(ROOT))
    if key not in SOURCES:
        h = hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda: f.read(65536), b''): h.update(b)
        SOURCES[key] = h.hexdigest()
    return p

def table(p):
    p = track(p)
    if p:
        with p.open(encoding='utf-8-sig', newline='') as f:
            yield from csv.DictReader(f)

def write(name, rows):
    if not rows: return
    with (OUT/name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    OUT.mkdir(exist_ok=False)
    rows = []
    for r in table('results/ppt_results_update_064/all_80_frozen_reference_screen.csv'):
        if r['site'] != 'SY': continue
        y,e = float(r['yield_kg_ha']),float(r['best_conventional_yield'])
        rows.append(dict(cohort=r['regime'],seed=r['seed'],yield_kg_ha=y,I=float(r['irrigation_mm']),N=float(r['nitrogen_kg_ha']),PFP_N=r['PFP_N'],passed=r['provisional_pass'],failures=r['failure_reasons'],route=r['yield_resource_route'],yield_gap_best=y-e,yield_gap_95pct=y-.95*e,irrigation_events=r['irrigation_events_per_year'],small_fraction=r['small_15mm_fraction'],distinct_schedules=r['distinct_action_schedules'],operation_gate=r['operation_gate'],temporal_gate=r['temporal_gate'],anchor_gate=r['anchor_materiality_gate'],screen_version='064 frozen 233',source=r['source']))
    forecast = list(table('results/sy_forecast_candidate_screen_101_20261023/seed_screen.csv'))
    # Forecast screen retains its own baseline; do not borrow historical thresholds.
    for r in forecast:
        fails=[]
        if r['route']=='none': fails.append('yield_resource')
        for key,label in [('operation_gate','operations'),('temporal_gate','fixed_10_year_schedule'),('anchor_gate','no_material_gain_vs_anchor')]:
            if r[key]=='False': fails.append(label)
        rows.append(dict(cohort='forecast',seed=r['seed'],yield_kg_ha=float(r['yield_kg_ha']),I=float(r['I']),N=float(r['N']),PFP_N='',passed=r['passed'],failures=';'.join(fails),route=r['route'],yield_gap_best='',yield_gap_95pct='',irrigation_events=r['irrigation_events_per_year'],small_fraction=r['small_fraction'],distinct_schedules=r['distinct_sequences'],operation_gate=r['operation_gate'],temporal_gate=r['temporal_gate'],anchor_gate=r['anchor_gate'],screen_version='101 existing screen',source='results/sy_forecast_candidate_screen_101_20261023/seed_screen.csv'))
    write('all_24_seed_attribution.csv',rows)
    yearly=[]; checkpoints=[]
    for seed in range(8):
        folder = ROOT / ('results/sy_forecast_seed0_100k_091_20261022' if seed==0 else f'results/sy_forecast_seeds1_7_095_20261022/seed{seed}')
        for ck in (25000,50000,75000,100000):
            vals=[]
            for year in range(2014,2024):
                p=track(folder/f'eval_{ck}_{year}_summary.json')
                if p: vals.append(json.loads(p.read_text(encoding='utf-8-sig')))
            if vals:
                checkpoints.append(dict(seed=seed,checkpoint=ck,years=len(vals),yield_kg_ha=statistics.mean(v['yield_kg_ha'] for v in vals),I=statistics.mean(v['I'] for v in vals),N=statistics.mean(v['N'] for v in vals),reward_mean=statistics.mean(v['reward_sum'] for v in vals) if all('reward_sum' in v for v in vals) else ''))
        for year in range(2014,2024):
            p=track(folder/f'eval_100000_{year}_steps.jsonl')
            if not p: continue
            ie=[]; ne=[]; reward=0.; bad=0; count=0
            with p.open(encoding='utf-8-sig') as f:
                for line in f:
                    v=json.loads(line);count+=1;reward+=v.get('reward',0)
                    if v.get('I',0)>0: ie.append((v['step'],v['I']))
                    if v.get('N',0)>0: ne.append((v['step'],v['N']))
                    if 'mask' in v and not v['mask'][int(v['action'])]:bad+=1
            yearly.append(dict(seed=seed,year=year,steps=count,I=sum(x[1] for x in ie),N=sum(x[1] for x in ne),I_events=len(ie),small_events=sum(x[1]<=15 for x in ie),I_schedule=json.dumps(ie),N_schedule=json.dumps(ne),reward_sum=reward,illegal_actions=bad))
    write('forecast_80_year_action_audit.csv',yearly)
    write('forecast_checkpoint_trends.csv',checkpoints)
    response=[r for r in table('results/forecast_policy_response_127_20261027/policy_variant_160.csv') if r['site']=='SY']
    write('existing_SY_forecast_perturbation.csv',response)
    summary=[]
    for cohort in ('historical','augmented','forecast'):
        rr=[r for r in rows if r['cohort']==cohort]
        counts=collections.Counter(x for r in rr for x in r['failures'].split(';') if x)
        summary.append(dict(cohort=cohort,n=len(rr),passed=sum(r['passed']=='True' for r in rr),**{k:counts[k] for k in ['yield_resource','operations','fixed_10_year_schedule','no_material_gain_vs_anchor']}))
    write('cohort_failure_counts.csv',summary)
    report=['# SY 全 seed 失败归因（只读）','', '## 范围与口径','历史/增强各8 seed沿用064冻结筛选；预报8 seed沿用101筛选。不同版本不合并计算统一成功率。全部为已有年份的描述性诊断。','', '|组别|通过|产量资源未过|操作未过|固定模板|缺少相对收益|','|---|---:|---:|---:|---:|---:|']
    for r in summary: report.append(f"|{r['cohort']}|{r['passed']}/{r['n']}|{r['yield_resource']}|{r['operations']}|{r['fixed_10_year_schedule']}|{r['no_material_gain_vs_anchor']}|")
    report+=['','原因可重叠。缺少相对已有候选收益不是技术失败。门槛仅沿用，未重调。','', '## 预报组逐 seed','|seed|产量|I|N|原筛选未通过原因|','|---|---:|---:|---:|---|']
    for r in rows:
        if r['cohort']=='forecast':report.append(f"|{r['seed']}|{r['yield_kg_ha']:.2f}|{r['I']}|{r['N']}|{r['failures'] or '通过'}|")
    report+=['','## 证据解释与下一步','1. 操作门槛、模板化、产量资源权衡均有独立失败实例，不能全部归为优化不稳定。','2. checkpoint表保留所有已有阶段，不选择最佳checkpoint；回报仅为日志逐步回报总和，不能替代物理指标。','3. existing_SY_forecast_perturbation.csv仅复用127固定状态预报扰动；它反映策略依赖，不能证明闭环收益或因果改善。','4. 本轮没有训练、DSSAT或反事实回放；不能由固定动作推断神经网络完全不读取天气。','', '## 尚未闭环的机制','训练奖励组成与筛选目标逐项对照、折扣回报、KL/熵/critic日志与具体模型绑定、逐日水氮胁迫和生育期匹配尚未完成。本报告不据此确认奖励错配或信用分配为因果主因。','历史/增强组原表部分source为空：不伪造逐日证据；未重新核算其原筛选。预报模型为100000检查点，不冒充final100080。','', '## 最小后续实验建议','先核对小灌失败seed0/5的事件成本与奖励；对模板seed3/6/7核对现有扰动响应；对仅anchor失败seed2不称为算法失败。再按证据选择单个事件删减回放；本轮不执行。']
    (OUT/'report_zh.md').write_text('\n'.join(report),encoding='utf-8')
    for f in [ROOT/'prompt_02/065_sy_seed_failure_attribution.md',Path(__file__)]:track(f)
    (OUT/'provenance.json').write_text(json.dumps(SOURCES,ensure_ascii=False,indent=2),encoding='utf-8')
    verification=dict(seeds=len(rows),forecast_years=len(yearly),checkpoints=len(checkpoints),perturbation_rows=len(response),missing_files=GAPS,training_runs=0,dssat_runs=0,illegal_actions=sum(r['illegal_actions'] for r in yearly))
    assert len(rows)==24 and len(yearly)==80 and verification['illegal_actions']==0,verification
    (OUT/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False));print(json.dumps(verification,ensure_ascii=False));print(OUT)

if __name__=='__main__':main()
