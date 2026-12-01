"""File-only final delivery audit; no new DSSAT calls."""
from pathlib import Path
import json,hashlib
import pandas as pd
from PIL import Image
R=Path(__file__).resolve().parents[1];B=R/'results/original_7_14_all_sites_models_10years_20261130';O=B/'daily_comparisons_2023'
def get(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files=list((B/'cases').glob('*/*/2023/complete.json'));assert len(files)==20
models=pd.read_csv(B/'frozen_models.csv').set_index(['site','method']);manifest=pd.read_csv(O/'plot_manifest.csv');assert len(manifest)==20 and not manifest.duplicated(['site','method']).any();checked=[]
for fp in files:
 row=get(fp);site,method=row['site'],row['method'];root=fp.parent;identity=get(root/'identity.json');model=models.loc[(site,method)]
 assert row['seed']==int(model.seed) and row['step']==int(model.step);assert identity['model_sha256']==model.model_sha256==sha(R/model.model);assert sha(R/identity['actual_weather'])==identity['actual_weather_sha256']
 assisted=R/get(root/'reuse.json')['source'] if row['reused'] else root
 assert get(assisted/'verification.json')['status']=='PASS'
 for arm,branch in [('original',root/'branches/original'),('assisted',assisted/'branches/actual_verification')]:
  result=get(branch/'result.json');records=get(branch/'decisions.json');assert sum(v['applied']//4*15 for v in records)==row[f'{arm}_irrigation'];assert sum(v['applied']%4*40 for v in records)==row[f'{arm}_nitrogen'];assert abs(result['yield_kg_ha']-row[f'{arm}_yield_kg_ha'])<1e-7
 if site=='FQ':assert identity['reset_protocol']=='cold_process_reset_project_local_v1'
 fig=manifest[(manifest.site==site)&(manifest.method==method)].iloc[0]
 for ext in ['png','pdf','svg']:assert (O/fig[ext]).stat().st_size>2000
 with Image.open(O/fig.png) as image:assert image.width>=1500 and image.height>=600;image.verify()
 assert (O/fig.pdf).read_bytes().startswith(b'%PDF-')
 checked.append(dict(site=site,method=method,seed=row['seed'],checkpoint=row['step'],actual_trajectory_verified=True,model_hash_verified=True,weather_hash_verified=True,three_formats_verified=True))
d=pd.DataFrame([get(p) for p in files]);strict_gain=d.joint_pass & ((d.yield_delta>1e-7)|(d.water_delta<0)|(d.nitrogen_delta<0));summary=dict(status='PASS',pairs=20,png=20,pdf=20,svg=20,all_actual_trajectories_verified=True,FQ_cold_reset_repair_verified=True,model_and_weather_hashes_verified=True,joint_pass_pairs=int(d.joint_pass.sum()),strict_gain_pairs=int(strict_gain.sum()),yield_lower_pairs=int((d.yield_delta < -1e-7).sum()),scope='2023 only; full 200-case queue is separate')
(O/'delivery_audit_2023.json').write_text(json.dumps(dict(summary=summary,checks=checked),indent=2),encoding='utf-8')
columns={'site':'站点','method':'模型','seed':'seed','step':'checkpoint','original_yield_kg_ha':'原产量_kg_ha','assisted_yield_kg_ha':'辅助后产量_kg_ha','yield_change_pct':'产量变化_pct','original_irrigation':'原灌溉_mm','assisted_irrigation':'辅助后灌溉_mm','original_nitrogen':'原氮_kg_ha','assisted_nitrogen':'辅助后氮_kg_ha','joint_pass':'产量不降且水氮不增'}
d.sort_values(['site','method'])[list(columns)].rename(columns=columns).to_csv(O/'2023汇报指标表.csv',index=False,encoding='utf-8-sig')
note='# 2023年五站四模型：逐日预报辅助对照\n\n20组、20张图全部完成，PNG/PDF/SVG各20个。每组固定原seed/checkpoint，无新训练；全部来自独立实际天气轨迹核验。图内两组均使用实际PlantGro.OUT的WSPD/NSTD，日期每10天一刻度。\n\n'+f'严格联合达标（产量不降且I/N均不增）：{summary["joint_pass_pairs"]}/20；其中至少一项严格改善：{summary["strict_gain_pairs"]}/20；减产：{summary["yield_lower_pairs"]}/20。达标不等于每项均改善，原样不动不算新增收益。\n\n'+'本批只含每站每模型一个代表策略、一个年份，不作多种子稳定性或跨年泛化结论。原模型与原版7/14天规则包配对，没有同优化器无未来预报组，不能把收益全部归因天气信息。FQ已修复Fortran进程重置复用导致的前史差异；四模型冷启动基线产量/I/N不变，实际轨迹核验通过，规则和容差未修改。\n\n所有图及实际指标见index.html、paired_metrics_2023.csv、2023汇报指标表.csv；模型清单见plot_manifest.csv；数据校验见delivery_audit_2023.json。其余年份继续由200组合队列计算，不能把2023交付视为全部十年完成。\n'
(O/'2023汇报说明.md').write_text(note,encoding='utf-8');print(summary)
