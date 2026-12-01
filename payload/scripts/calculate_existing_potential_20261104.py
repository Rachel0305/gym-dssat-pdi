"""Potential achieved by existing whole policies, not optimization upper bounds."""
import csv
from pathlib import Path
B=Path(__file__).resolve().parents[1]/'results/strategy_value_existing_20261104'
def read(name):
    with (B/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
summary=read('candidate_value_summary.csv');yearly=read('yearly_paired.csv');out=[]
for r in summary:
    rows=[v for v in yearly if v['candidate']==r['candidate'] and v['control']==r['control']]
    for floor in [1.0,.99,.95]:
        avg_ratio=1+float(r['yield_change_pct'])/100
        valid=[v for v in rows if float(v['baseline_Y'])>0 and float(v['Y'])>0]
        preserved=[v for v in valid if float(v['Y'])>=floor*float(v['baseline_Y'])]
        caps=float(r['I'])<=sum(float(v['baseline_I']) for v in rows)/10 and float(r['N'])<=sum(float(v['baseline_N']) for v in rows)/10
        out.append(dict(candidate=r['candidate'],control=r['control'],yield_floor=floor,mean_yield_floor_pass=avg_ratio>=floor,mean_I_N_caps_pass=caps,resource_constrained_yield_gain_kg_ha=float(r['delta_Y']) if caps and float(r['delta_Y'])>0 else '',resource_constrained_yield_gain_pct=float(r['yield_change_pct']) if caps and float(r['delta_Y'])>0 else '',preserved_yield_saved_I_mm=float(r['saved_I']) if avg_ratio>=floor and caps else '',preserved_yield_saved_I_pct=r['saved_I_pct'] if avg_ratio>=floor and caps else '',preserved_yield_saved_N_kg_ha=float(r['saved_N']) if avg_ratio>=floor and caps else '',preserved_yield_saved_N_pct=r['saved_N_pct'] if avg_ratio>=floor and caps else '',positive_baseline_years=len(valid),years_yield_floor_pass=len(preserved),years_floor_and_both_caps=sum(float(v['I'])<=float(v['baseline_I']) and float(v['N'])<=float(v['baseline_N']) for v in preserved),status='provisional_FQ_2018_zero_yield' if r['candidate'].startswith('FQ') else 'existing_screened_policy_descriptive'))
with (B/'potential_by_yield_floor.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
lines=['# 现有完整策略可实现潜力','', '潜力限定为已有候选策略相对既定对照已实现的幅度，不是行动空间上限或未来增产预测。分别保留Expert和Recorded，不跨seed拼接。','增产口径：十年平均灌溉和施氮各自不超过对照，且平均产量增加。','保产节资口径：平均产量达到对照100%、99%或95%，且平均水氮均不增加。表中给出节水、减氮实际差值；逐年同时达标次数另列。','分母为零时百分比空缺。FQ主差值保留2018，但零产年不算保产成功，正产有效年数9；FQ结果暂定。','这是均值条件筛选，不等价于每年达标，更不是统计非劣效证明。约束与产量阈值均明确列出，不改变原筛选记录。','', 'SY基础seed6：相对Expert，100%均值保产不通过，99%与95%通过；节水131mm（49.25%），减氮57kg/ha（19.19%），平均减产72.6kg/ha（0.73%）。95%逐年保产9/10，水氮每年均不增；100%逐年保产5/10。相对Recorded新增灌溉135mm，故不满足水氮均不增加的潜力口径。','详细结果见potential_by_yield_floor.csv，空缺表示未满足相应条件，不代表已证明潜力为零。']
(B/'potential_methods_zh.md').write_text('\n'.join(lines),encoding='utf-8')
print(f'Wrote {len(out)} policy-control-threshold rows')
