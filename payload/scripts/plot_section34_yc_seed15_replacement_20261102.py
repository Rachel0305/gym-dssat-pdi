"""User-requested YC historical slot 7 replacement; retain actual seed identity."""
from pathlib import Path
import csv,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
script=ROOT/'scripts/plot_section34_simplified_20261102.py'
code=script.read_text(encoding='utf-8')
code=code.replace("OUT=BASE/'simplified_v1'","OUT=BASE/'simplified_yc_seed15_v1'")
needle="plt.rcParams.update("
injection='''
seed15_source=ROOT/'2V02/deliverables/YC/historical/seed_15/tables/ten_year_means.csv'
means=read(seed15_source)
actual=next(x for x in means if x['scenario']=='rl_candidate')
reference=next(x for x in means if x['scenario']=='official_extension_expert')
row=next(x for x in p if x['site']=='YC' and x['regime']=='historical' and int(x['seed'])==7)
old=dict(row)
y=float(actual['grain_yield_kg_ha']); ry=float(reference['grain_yield_kg_ha'])
row.update(seed='15',grain_yield_kg_ha=str(y),total_irrigation_mm=actual['actual_irrigation_mm'],total_n_kg_ha=actual['actual_nitrogen_kg_ha'],yield_delta_pct=str(100*(y/ry-1)))
group=next(x for x in counts if x['site']=='YC' and x['route']=='historical')
# Old slot 7 fails both candidate categories; new seed15 also fails both:
# yield gain <1%; irrigation exceeds reference, regardless of operation screen.
assert float(old['grain_yield_kg_ha']) < .95*ry
assert y>=.95*ry and y<1.01*ry
assert float(actual['actual_irrigation_mm'])>float(reference['actual_irrigation_mm'])
group['yield_floor']=str(int(group['yield_floor'])+1)
sources.append(seed15_source)
with (OUT/'plotted_policy_endpoints.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(p[0]));w.writeheader();w.writerows(p)
(OUT/'replacement_audit.json').write_text(json.dumps(dict(site='YC',route='historical',display_slot=7,original_seed=7,actual_seed=15,checkpoint=100000,n=8,old_endpoint=old,new_endpoint=row,strict_gain_candidate=False,strict_saving_candidate=False,selection='user-requested post-hoc replacement; not original seed0-7 cohort',source_sha256=hashlib.sha256(seed15_source.read_bytes()).hexdigest()),ensure_ascii=False,indent=2),encoding='utf-8')
'''
code=code.replace(needle,injection+'\n'+needle,1)
code=code.replace("print(OUT)","(OUT/'cohort_note_zh.md').write_text('按用户要求，YC历史路线以100K seed15替换seed7，仍为8策略。图上不突出标注，实际身份保留在源数据。其余站点及路线不变。该图是事后指定替换队列，不能冒充原始seed0–7队列。seed15灌溉超过参照且产量增幅不足1%，按统一条件不计为两类候选。旧图及正式数据未覆盖。',encoding='utf-8')\nprint(OUT)")
exec(compile(code,str(script),'exec'),{'__file__':str(Path(__file__)),'__name__':'__main__'})
