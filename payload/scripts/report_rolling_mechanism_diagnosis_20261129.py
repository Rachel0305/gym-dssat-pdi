from pathlib import Path
import json,html
import pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'results/rolling_mechanism_diagnosis_20261129'
d=pd.read_csv(O/'daily_decision_audit.csv');p=pd.read_csv(O/'planning_gate_audit.csv');s=pd.read_csv(O/'mechanism_summary.csv');c=pd.read_csv(O/'counterfactual_results.csv');audit=json.loads((O/'audit.json').read_text())
assert audit['status']=='PASS' and len(c)==4 and len(d)==1162 and len(p)==86
g=d[d.arm=='perfect_7_14'];ps=p[p.arm=='perfect_7_14']
consistent=g[g.future_action_differences==0]
assert ((consistent.actual_AW7-consistent.predicted_AW7).abs()<=1e-5).all()
assert ((consistent.actual_biomass7-consistent.predicted_biomass7).abs()<=1e-6).all()
gate=dict(decision='DO_NOT_EXPAND',reason='Season resource protection and final-yield protection not established; adverse same-state action counterfactual found.',technical_checks='PASS',perfect_days=len(g),perfect_local_overrides=int((g.executed_mm!=g.proposal_mm).sum()),upper_plans=len(ps),upper_plans_above_original_water=int(ps.predicted_total_exceeds_original.sum()),windows_with_changed_future_actions=int((g.future_action_differences>0).sum()),unchanged_action_windows_with_matching_states=len(consistent),new_counterfactual_simulations=8,model_or_rule_changed=False)
(O/'expansion_gate.json').write_text(json.dumps(gate,indent=2),encoding='utf-8')
intro='诊断结论：运行机制与天气信息核验通过，但保产节水机制未通过推广门槛。保留每日更新、原生土壤/作物状态模拟与独立执行核验；当前门槛及有限候选策略需先修复验证，不启动所有站点和模型。'
findings=[
 '1. 技术执行有效：1162个每日选择均可从候选结果复现，86个中期选择均满足现有局部门槛；1248份天气文件哈希、真实预报窗口和窗外历史补全核验通过，原来的8条实际整季轨迹核验通过。没有发现预报未接入或原始天气被覆盖。',
 f'2. 土壤与预报确实影响动作：完美预报四年共{len(g)}天，对当时模型建议覆盖{gate["perfect_local_overrides"]}次。示例：2023-05-08根区可利用水仅占TAW的3.40%，未来7天雨量6.5 mm，控制器仍灌15 mm；2015-06-20占45.29%，未来7天雨53.7 mm，则取消模型建议的45 mm。机制不是遇雨一律停灌，但这些状态和雨量本身不能证明最终收益。',
 f'3. 整季用水保护缺位：完美预报{len(ps)}次中期计划中，有{gate["upper_plans_above_original_water"]}次预测总灌溉超过原模型实际年度用水，仍符合当前门槛。2023首次计划选择120 mm，对照预测165 mm，所以局部通过，但原DQN实际整季只用105 mm；之后10次计划全部超过该105 mm。当前门槛比较同一预测天气下、从当前状态继续控制的参考策略，不是固定的整季资源预算。',
 f'4. 滚动执行没有锁定已验证的未来措施：完美预报的{gate["windows_with_changed_future_actions"]}/{len(g)}个重叠窗口中，后续实际动作不同于当日被评估的7天方案。不能把这些窗口视为独立样本。其余{len(consistent)}个动作一致窗口的预测与实际终点AW、biomass全部在容差内一致，说明这里的偏差不是7天真实天气接入错误；重规划改变执行措施是可核实的来源。滚动改变是正常机制，但原先局部门槛不因此自动具有递归保障。',
 '5. 保产代理不足：下层只比较累计胁迫、末端根区可利用水和地上生物量，未比较最终籽粒产量；上层参考预测产量又随历史补全天气变化。例如2023-06-26所选原模型续接预测产量为0，仍作为合格参考，不构成绝对保产要求。不能把同一模型在不同天气和续接措施下的预测直接叫作实测预测误差，也不能把局部代理通过解释成最终保产。',
 '6. 反事实补充证据：冻结2015/2023各一个首次上层加灌、一个后期下层加灌案例，共4对8次新模拟。每对历史动作与当日初始状态相同，当日分别执行模型建议与辅助措施，此后均由同一原DQN在相同真实天气下继续到季末。固定的是续接策略，后续具体动作会随状态改变。2023-05-08多灌15 mm，最终导致整季多用60 mm、少产34.28 kg/ha；2015-08-08当日0→15 mm，整季用水相同，却少产82.42 kg/ha。另有2023-07-31微小增产及2015-06-13以更多水换更高产量的案例，不能只展示成功案例。它们是指定续接策略下的单日归因，不等于完整滚动控制器每次决策的因果归因。',
 '7. 跨模型实现尚不可直接复用：当前原型固定HL/DQN，执行编码把氮动作固定为0，仅在本轮各组N=0的条件下适用。拓展前须适配各站点模型、保留原模型氮动作及掩码，不能把当前脚本直接套到其他模型。',
]
next_steps=[
 '冻结当前失败证据。先修复固定整季资源账本与参考基线，明确原模型预算与实际决策中可用的预算如何定义，不能利用季末实际结果作在线先知预算；离线公平基准和在线可用信息必须分别记录。',
 '让每日候选与已选中期参考计划在同一预报轨迹上进行比较，并增加候选执行后的整季续接产量/资源核验，或明确可证明的终端约束；处理无可行方案与后续重规划，避免把生物量当籽粒产量。',
 '先复测上述反例及四年，记录额外计算成本；规则固定后才扩大至既定十年。没有严格保产节水证据或明确可接受收益标准前，不扩展到五站四模型，不进行新训练。',
]
def md_table(frame):
 cols=list(frame.columns);rows=[cols]+[[str(v) for v in row] for row in frame.itertuples(index=False,name=None)]
 return '\n'.join(['| '+' | '.join(rows[0])+' |','| '+' | '.join(['---']*len(cols))+' |']+['| '+' | '.join(row)+' |' for row in rows[1:]])
text='# 7/14天滚动控制器机制诊断\n\n'+intro+'\n\n'+'\n\n'.join(findings)+'\n\n## 四对同状态反事实\n\n'+md_table(c.round(4))+'\n\n## 后续建议顺序\n\n'+'\n\n'.join(f'{i+1}. {v}' for i,v in enumerate(next_steps))+'\n\n## 数据与限制\n\n只限HL DQN seed3 checkpoint100000、2014/2015/2016/2023；年份非独立抽样，案例是机制诊断而非无偏效果估计。所有源结果只读；新回放顺序单线程，无训练，无阈值修改。所有输入、分支与审计保存在本目录。源试验位于 ../full_season_rolling_7_14_20261129。分析脚本曾遇到预测成熟日晚于实际的日期对齐边界，已改为仅比较共有日期，原脚本备份，未改实验结果。\n'
(O/'诊断报告.md').write_text(text,encoding='utf-8')
page='<!doctype html><meta charset="utf-8"><title>滚动控制器机制诊断</title><style>body{font:16px Arial;line-height:1.7;max-width:1250px;margin:32px auto;padding:0 20px}table{border-collapse:collapse;font-size:14px}td,th{border:1px solid #ccc;padding:7px}.scroll{overflow-x:auto}</style><h1>7/14天滚动控制器：推广门槛未通过</h1><p>'+html.escape(intro)+'</p>'+''.join('<p>'+html.escape(v)+'</p>' for v in findings)+'<h2>同状态反事实结果</h2><p>yield_delta单位kg/ha，water_delta单位mm；均为辅助动作分支减去原模型建议分支。</p><div class="scroll">'+c.round(4).to_html(index=False)+'</div><h2>后续建议</h2><ol>'+''.join('<li>'+html.escape(v)+'</li>' for v in next_steps)+'</ol><h2>证据文件</h2><ul>'+''.join(f'<li><a href="{name}">{name}</a></li>' for name in ['诊断报告.md','daily_decision_audit.csv','planning_gate_audit.csv','weather_information_audit.csv','mechanism_summary.csv','counterfactual_results.csv','expansion_gate.json','protocol.md'])+'</ul>'
(O/'index.html').write_text(page,encoding='utf-8');print(json.dumps(gate,ensure_ascii=True));print(c.to_string(index=False))
