from pathlib import Path
import json,csv
root=Path.cwd();out=root/'results/sy_forecast_diagnostic_092_20261022';data=json.loads((out/'result.json').read_text());verified=[]
for s in data['summaries']:
 if s['kind']!='shuffle':continue
 tag=f"diagnostic_shuffle_{s['year']}_{s['repeat']}"
 steps=[json.loads(x) for x in (out/f'{tag}_steps.jsonl').read_text().splitlines()]
 decisions=json.loads((out/f'{tag}_decisions.json').read_text())
 assert len(steps)==len(decisions)
 assert all(a['action']==b['supplied_action'] for a,b in zip(steps,decisions))
 changed=sum(any(abs(a-b)>1e-7 for a,b in zip(row['obs'][25:],d['supplied_forecast'])) for row,d in zip(steps,decisions))
 assert changed>0
 verified.append(dict(year=s['year'],repeat=s['repeat'],weather_vector_changed_steps=changed,total_steps=len(steps),executed_matches_supplied_policy=True))
(out/'perturbation_execution_verification.json').write_text(json.dumps(dict(status='passed',runs=verified,note='steps.jsonl obs/supplied_forecast records physical true weather from shared rollout; actual policy replacement vectors are in *_decisions.json supplied_forecast. Actions are verified against these decisions.'),indent=2))
lines=['# 092：SY seed0 100K天气输入响应诊断','', '现有091全部40次评估经离线核对通过：动作合法、正常结束、水氮合计、PFP_N和比较表一致。产量沿用归档DSSAT衍生汇总，未独立重新解析Summary.OUT。', '', '主终点平均产量+137.76kg/ha（+1.37%），灌溉240→180mm（-25%），施氮236→240kg/ha（+1.69%）；平均年度PFP_N为42.5431对42.6495（约-0.25%）。8/10年增产，但未通过预先冻结的不增加水氮投入规则，不修改规则。', '', '固定首年/下中位年/末年2014、2018、2023，各先复现，再做3次预先固定置换。全部12次模拟完成。三个原回放逐步输入、mask、动作、水氮一致，产量完全相同。', '', '|年份|重复|产量差kg/ha|灌溉差mm|施氮差kg/ha|同状态动作改变/多合法动作时点|轨迹动作改变|', '|---|---:|---:|---:|---:|---:|---:|']
for s in data['summaries']:
 if s['kind']=='shuffle':lines.append(f"|{s['year']}|{s['repeat']}|{s['delta_yield']:.4f}|{s['delta_I']:.1f}|{s['delta_N']:.1f}|{s['same_state_changed']}/{s['same_state_eligible']}|{s['trajectory_action_changes']}/{s['steps']}|")
lines+=['', '执行核验：9次置换均确实改变天气输入向量，*_decisions.json保存实际供给策略的12维向量；执行动作与其策略输出一致。共享rollout的*_steps.jsonl保留真实物理天气观测，不应将其中supplied_forecast字段误当本诊断替换后的向量；以decisions文件为准。', '', '解释：本次在选定三个年份、9个置换下，未发现天气输入对确定性动作的响应，产量与水氮均完全相同。这不能证明网络概率/价值函数不受影响，也不能证明所有年份都不响应或预报普遍无价值；时间打乱不是业务误差预报。091相对基线的节水/产量差不能据此归功于有效使用预报，仍可能混有输入维度/初始化和单seed学习路径差异。', '', '管理差异：2018基线N事件(step,kg/ha)=(0,40),(12,40),(35,40),(43,80)，预报版=(0,120),(54,40),(61,40),(68,40)；2023基线=(0,40),(12,40),(35,40),(42,40),(49,80)，预报版=(0,120),(60,40),(67,40),(74,40)。这些描述时序，不证明减产机制。旧基线daily日期字段未在本轮独立核验，不能按其日期标签与已核验的091动作日直接对齐。', '', '建议：暂不扩seed/站点或新增训练，保留为单seed输入方案试点及无确定性动作响应的局限结果。不择优替换100K终点。若下一步研究软概率响应，仅做冻结状态离线检查，另行冻结方案。清理088/089仍受先前策略拦截，本轮未尝试绕过。', '', '资源和原文件保护：见各stage_resources.json及protected_files_check.json；最终保护文件须unchanged=true才能视为有效完成。']
(out/'report_zh.md').write_text('\n'.join(lines),encoding='utf-8')
print(json.dumps(verified))
