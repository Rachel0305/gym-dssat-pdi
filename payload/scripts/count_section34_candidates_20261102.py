"""Explicit exploratory candidate rules; no training or simulation."""
from pathlib import Path
import csv,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/section34_evidence_20261102'
OUT=BASE/'candidate_screening_v1';OUT.mkdir(exist_ok=False)
src=BASE/'all_120_verified_policies.csv'
with src.open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
for r in rows:
    y,i,n,ry,ri,rn=[float(r[k]) for k in ['grain_yield_kg_ha','total_irrigation_mm','total_n_kg_ha','reference_yield','reference_I','reference_N']]
    r['yield_gain']=y>=1.01*ry
    r['yield_floor']=y>=.95*ry
    r['resource_nonincrease']=i<=ri and n<=rn
    r['saving_at_least_10pct']=i<=.9*ri or n<=.9*rn
    r['operation_pass']=float(r['small_15mm_fraction'])<=2/3 and float(r['frequency_ratio_expert'])<=1.5
    r['yield_resource_saving']=r['yield_floor'] and r['resource_nonincrease'] and r['saving_at_least_10pct']
    r['saving_operation_candidate']=r['yield_resource_saving'] and r['operation_pass']
    r['candidate_union']=r['yield_gain'] or r['saving_operation_candidate']
    r['candidate_overlap']=r['yield_gain'] and r['saving_operation_candidate']
fields=['yield_gain','yield_floor','resource_nonincrease','saving_at_least_10pct','operation_pass','yield_resource_saving','saving_operation_candidate','candidate_overlap','candidate_union']
counts=[]
for route in ['historical','augmented','forecast']:
    for site in ['SY','HL','LC','YC','FQ']:
        rr=[r for r in rows if r['site']==site and r['regime']==route];assert len(rr)==8
        counts.append(dict(site=site,route=route,n=8,**{k:sum(r[k] for r in rr) for k in fields},gain_seeds=','.join(r['seed'] for r in sorted(rr,key=lambda r:int(r['seed'])) if r['yield_gain']),saving_operation_seeds=','.join(r['seed'] for r in sorted(rr,key=lambda r:int(r['seed'])) if r['saving_operation_candidate'])))
def save(name,rr):
    with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
save('counts_15_groups.csv',counts);save('all_120_screening.csv',rows)
lines=['# 筛选条件与逐站seed数量','', '固定100K、每站每路线8个seed；每个策略先计算2014–2023十年平均产量、灌溉和施氮，再与本站冻结参照比较。SY/HL/YC/FQ为Expert，LC为Farmer template。','', '## 条件','', '|类别|条件|','|---|---|','|增产候选|平均产量≥参照101%；此标签本身不限制水氮投入或操作|','|保产底线|平均产量≥参照95%|','|水氮不增加|平均灌溉≤参照，且平均施氮≤参照|','|至少一项节省10%|灌溉≤参照90%，或施氮≤参照90%|','|操作筛查|≤15 mm灌溉事件占比≤2/3，且灌溉频率≤Expert的1.5倍|','|保产节资候选|同时满足保产底线、水氮不增加、至少一项节省10%及操作筛查|','|固定日程|仅描述，不否决候选|','', '上述为已有事后探索性条件，不是预注册成功率、统计非劣效或田间部署标准。操作指标沿用归档口径；未重新模拟。各单项条件可以重叠。','']
for route,title in [('historical','历史路线'),('augmented','天气增强路线'),('forecast','理想预报路线')]:
    lines += ['## '+title,'','|站点|增产候选|保产节资候选（含操作）|两类重叠|任一类（去重）|增产seed|保产节资seed|','|---|---:|---:|---:|---:|---|---|']
    for r in counts:
        if r['route']==route:lines.append('|'+ '|'.join([r['site'],str(r['yield_gain'])+'/8',str(r['saving_operation_candidate'])+'/8',str(r['candidate_overlap']),str(r['candidate_union'])+'/8',r['gain_seeds'] or '无',r['saving_operation_seeds'] or '无'])+'|')
    lines+=['']
lines += ['## 单项条件数量','', '|站点/路线|保产底线|水氮不增加|至少一项节省10%|操作通过|保产+节资（未加操作）|','|---|---:|---:|---:|---:|---:|']
for r in counts:lines.append('|'+r['site']+'/'+r['route']+'|'+'|'.join(str(r[k])+'/8' for k in ['yield_floor','resource_nonincrease','saving_at_least_10pct','operation_pass','yield_resource_saving'])+'|')
lines+=['','旧N3只含保产、水氮不增加及操作；本表保产节资候选另外要求至少一项节省10%，不得直接互换。所有结果沿用126共同FQ2018质量控制版本，路线合同尚未全部认证，仅作描述性比较。']
(OUT/'screening_tables_zh.md').write_text('\n'.join(lines),encoding='utf-8')
(OUT/'verification.json').write_text(json.dumps(dict(policies=len(rows),groups=len(counts),input_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),new_simulations=0),indent=2),encoding='utf-8')
print(json.dumps(counts,ensure_ascii=False))
