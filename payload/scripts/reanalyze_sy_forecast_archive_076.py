"""Low-memory fallback: recheck archived decisions with Python standard library only."""
from pathlib import Path
import csv,json,hashlib,statistics,math

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/sy_frozen_forecast_diagnostic_076_20261022/archive_reanalysis';OUT.mkdir(exist_ok=False)
sources={}
def read(rel,kind):
    p=ROOT/rel;h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(65536),b''):h.update(block)
    sources[rel]=h.hexdigest()
    with p.open(encoding='utf-8-sig',newline='') as f:return json.load(f) if kind=='json' else list(csv.DictReader(f))
def save(rows,name):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def true(v):return str(v).lower() in ['true','1']
trace=read('benchmark_results/143E2_sya_dual_branch_weather_reader_5k_validation/143E2_5k_state_trace.json','json')
old=read('benchmark_results/143E2_sya_dual_branch_weather_reader_5k_validation/143E2_5k_counterfactual_decisions.csv','csv')
forward=read('results/sy_frozen_forecast_diagnostic_076_20261022/attempt02/forward_reproduction_1381.csv','csv')
static=read('results/sy_frozen_forecast_diagnostic_076_20261022/attempt02/saved_contract_comparison.csv','csv')
assert len(trace)==len(old)==len(forward)==1381
rows=[]
for i,(s,o,f) in enumerate(zip(trace,old,forward)):
    assert int(o['year'])==s['year']==int(f['year']) and int(o['dap'])==s['dap']==int(f['dap'])
    assert int(o['real_action'])==s['actual_action']==int(f['actual_action'])==int(f['recomputed_action'])
    assert true(f['match'])
    assert int(f['step'])==s['step']
    nlegal=sum(s['mask']);assert nlegal==int(f['legal_action_count'])
    sc=int(o['swap_action'])!=int(o['real_action']);hc=int(o['shuffled_action'])!=int(o['real_action'])
    assert sc==true(o['swap_changed']) and hc==true(o['shuffled_changed'])
    assert s['mask'][int(o['swap_action'])] and s['mask'][int(o['shuffled_action'])]
    rows.append(dict(record_index=i,year=s['year'],step=s['step'],dap=s['dap'],legal_action_count=nlegal,real_action=s['actual_action'],swap_action=int(o['swap_action']),shuffled_action=int(o['shuffled_action']),swap_changed=sc,shuffled_changed=hc,swap_irrigation_changed=float(o['swap_i'])!=float(o['real_i']),swap_nitrogen_changed=float(o['swap_n'])!=float(o['real_n']),shuffled_irrigation_changed=float(o['shuffled_i'])!=float(o['real_i']),shuffled_nitrogen_changed=float(o['shuffled_n'])!=float(o['real_n'])))
save(rows,'archived_decisions_with_validated_masks_1381')
summaries=[]
for label,predicate in [('all_records',lambda r:True),('multiple_legal_actions',lambda r:r['legal_action_count']>1),('multiple_legal_actions_DAP_gt1',lambda r:r['legal_action_count']>1 and r['dap']>1),('single_legal_action',lambda r:r['legal_action_count']==1)]:
    q=[r for r in rows if predicate(r)]
    for variant in ['swap','shuffled']:
        count=sum(r[variant+'_changed'] for r in q)
        summaries.append(dict(variant=variant,denominator=label,n=len(q),action_changes=count,action_change_rate=count/len(q) if q else None,irrigation_changes=sum(r[variant+'_irrigation_changed'] for r in q),nitrogen_changes=sum(r[variant+'_nitrogen_changed'] for r in q),protocol='old archived DAP-based donors; recalculated eligibility denominators'))
save(summaries,'archived_sensitivity_corrected_denominators')
byyear=[]
for year in range(2014,2024):
    q=[r for r in rows if r['year']==year and r['legal_action_count']>1]
    byyear.append(dict(year=year,n_multiple_legal=len(q),swap_changes=sum(r['swap_changed'] for r in q),shuffle_changes=sum(r['shuffled_changed'] for r in q)))
save(byyear,'eligible_state_results_by_year')
models={
 'forecast':'benchmark_results/143E2_sya_originIC_dual_branch_weather_reader_5k',
 'zero_signal':'benchmark_results/152E3_sya_originIC_dual_branch_noforecast_control_5k_seed0'}
endpoints=[]
for branch,root in models.items():
    prefix='143E2' if branch=='forecast' else '152E3';data=read(root+'/evaluation/'+prefix+'_checkpoint_validation_summary.csv','csv');q=[r for r in data if int(r['checkpoint_step'])==5000]
    endpoints.append(dict(branch=branch,checkpoint=5000,seed=0,n_years=len(q),yield_mean=statistics.mean(float(r['final_grnwt']) for r in q),irrigation_mean=statistics.mean(float(r['total_irrigation']) for r in q),nitrogen_mean=statistics.mean(float(r['total_n']) for r in q)))
save(endpoints,'archived_endpoints_NOT_new_replay')
eligible=next(r for r in summaries if r['variant']=='swap' and r['denominator']=='multiple_legal_actions');shuffle=next(r for r in summaries if r['variant']=='shuffled' and r['denominator']=='multiple_legal_actions');forced=next(r for r in summaries if r['variant']=='swap' and r['denominator']=='single_legal_action')
status=dict(status='partial_execution_with_completed_low_memory_archive_reanalysis',real_actions_reproduced_in_partial_attempt=1381,archived_states_reconciled=1381,archived_contract_comparisons=len(static),archived_contract_comparisons_equal=all(true(r['equal']) for r in static),multiple_legal_states=eligible['n'],single_legal_states=forced['n'],archived_swap_changes=eligible['action_changes'],archived_swap_change_rate_on_multiple_legal=eligible['action_change_rate'],archived_shuffle_changes=shuffle['action_changes'],archived_shuffle_change_rate_on_multiple_legal=shuffle['action_change_rate'],new_step_matched_protocol_complete=False,new_probability_TV_complete=False,zero_signal_shared_bank_inference_complete=False,training=False,simulation=False,resource_stop_available_mb=162.4)
(OUT/'summary.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
text=f'''# SY冻结天气预报诊断：本轮完成项与停止项

## 1. 先说结论

**已有5K预报策略对部分有选择余地的状态有确定性动作响应。新的概率诊断尚未完成，不能宣布预报增益或直接扩大训练。** 本轮完成了全部1381真实动作前向复现，并以标准库重算旧5K诊断的合法动作分母；随后为避免OOM停止新的模型计算。

## 2. 新核实的动作分母

|统计范围|状态数|swap动作变化|shuffle动作变化|
|---|---|---|---|
'''
for label in ['all_records','multiple_legal_actions','multiple_legal_actions_DAP_gt1','single_legal_action']:
    s=next(r for r in summaries if r['variant']=='swap' and r['denominator']==label);h=next(r for r in summaries if r['variant']=='shuffled' and r['denominator']==label)
    text+=f'|{label}|{s["n"]}|{s["action_changes"]}（{100*s["action_change_rate"]:.2f}%）|{h["action_changes"]}（{100*h["action_change_rate"]:.2f}%）|\n'
text+=f'''
全1381状态中有{forced['n']}个状态只有一个合法动作，不能用它们的动作不变来证明策略不使用预报。swap的25次变化发生于灌溉选择，施氮变化0次；这是旧5K审计CSV与状态mask逐行对齐后的再分析，不是新闭环回放。原始全状态swap 1.81%与这里有选择余地分母下{100*eligible['action_change_rate']:.2f}%是同25次变化的不同分母，不应混用。

旧供体按DAP匹配，而原轨迹中出苗前后DAP可重复，新的同step跨年供体方案尚未执行完成。因此本结果只能说明旧协议下输入改变影响部分灌溉动作，不能称已证明严格时间对齐或收益改善。shuffle有响应也只是输入敏感性，不是负对照收益结果。

## 3. 哪些执行完成

- CPU张量前向在attempt02产出的1381条real动作全部与归档一致，本轮再逐行核对该文件、旧决策CSV和状态trace一致。模型未被修改。
- 保存manifest/模型元数据/基础YAML的{len(static)}项对照均一致。此为归档与声明对照，不等于已追溯全部运行时覆盖和临时DSSAT输入。
- 以原始CSV重列端点：预报{endpoints[0]['yield_mean']:.2f}、同结构零信号{endpoints[1]['yield_mean']:.2f} kg/ha，差{endpoints[0]['yield_mean']-endpoints[1]['yield_mean']:+.2f} kg/ha，两边灌溉与施氮均240。单seed、旧端点、不是本轮重评收益。
- 旧5K状态、动作合法性、按年有选择余地状态及动作变化数均有可复核CSV；标准库再分析不加载模型。

## 4. 哪些没有完成，以及原因

- 首两次模型计算遇到Windows NumPy/PyTorch OpenMP重复初始化冲突；第二次已输出动作完全复现表，冲突出现在后续统计阶段。
- 第三次为避免NumPy调用第二套BLAS，将期望值矩阵乘改为数学等价的逐项乘后求和；但模型推理开始前可用内存骤降到162.4MB，程序在自身RSS约234.8MB时按350MB可用内存保护阈值停止。没有降低阈值、没有启用KMP_DUPLICATE_LIB_OK、没有安装软件或终止其他进程。
- 因此新同step供体敏感性、概率总变差TV、期望水氮变化以及152E3共同状态库推理均未完成。不能用归档动作变化代替这些新统计。

## 5. 最小下一步

现在先保持现状，待机器有稳定可用内存后再恢复已写好的小批量诊断；不在内存不足时继续尝试。恢复时仍先做一个小批量smoke，检查OpenMP冲突是否真正排除，成功后才跑全部1381条。若冲突仍出现，切换到已配置项目环境而不改系统依赖；无可用环境则保留归档分析，不强行推理。

没有新收益证据前，论文仍只把预报作为探索性线索。完整正文和80模型主结果不受本轮资源失败影响。当前未运行DSSAT、未训练、未扩站点/seed、未修改奖励动作网络。
'''
(OUT/'冻结诊断_已完成结果与资源停止说明.md').write_text(text,encoding='utf-8')
sources['scripts/reanalyze_sy_forecast_archive_076.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(OUT/'source_sha256.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(status,ensure_ascii=False))
