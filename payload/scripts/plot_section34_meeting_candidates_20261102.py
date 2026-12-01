"""Meeting display includes an explicitly user-selected trade-off example."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'scripts/plot_section34_yc_seed15_replacement_20261102.py'
code=source.read_text(encoding='utf-8')
code=code.replace("OUT=BASE/'simplified_yc_seed15_v1'","OUT=BASE/'meeting_candidates_v1'")
code=code.replace("group['yield_floor']=str(int(group['yield_floor'])+1)","group['yield_floor']=str(int(group['yield_floor'])+1)\ngroup['saving_operation_candidate']='1'\n")
needle="exec(compile(code,str(script),'exec')"
replacement='''code=code.replace("Yield-retention / saving candidates", "Management candidates for discussion")
code=code.replace("Gain: yield ≥101% of reference. Retention / saving: yield ≥95%, neither input increased,", "Meeting version: discussion candidates include threshold-selected policies and a user-selected trade-off case.")
code=code.replace("at least one input reduced ≥10%, and operation screen passed. Categories are exploratory.", "These discussion counts are not uniform screening pass rates; strict counts are retained separately.")
'''
code=code.replace(needle,replacement+needle)
exec(compile(code,str(source),'exec'),{'__file__':str(Path(__file__)),'__name__':'__main__'})
out=ROOT/'results/section34_evidence_20261102/meeting_candidates_v1'
(out/'meeting_scope_zh.md').write_text('组会展示版：YC历史组以seed15替换seed7，仍8策略。讨论候选包括原严格保产节资候选及用户选定的YC历史seed15管理权衡案例。YC历史讨论候选数为1，增强严格候选seed5为1，因此两路线合计2个讨论案例。seed15不通过原统一候选条件，不能将该讨论数量当作严格筛选通过率。图上所有候选样式一致，不单独突出seed15。严格图表与原始数据保留。',encoding='utf-8')
