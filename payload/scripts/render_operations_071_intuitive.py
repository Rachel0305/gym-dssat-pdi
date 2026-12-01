"""Simplify presentation without changing underlying analysis or thresholds."""
from pathlib import Path
import json,hashlib
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/paper_operations_071_20261020/intuitive_v3';OUT.mkdir(exist_ok=False)
src=ROOT/'results/paper_operations_071_20261020/final_v2/site_counts_5.csv'
s=pd.read_csv(src)
counts=[int(s[c].sum()) for c in ['N1','N2','N3']]
risk=[int(s[c].sum()) for c in ['N2_with_annual_loss_gt5','N3_with_annual_loss_gt5']]
den=counts[1:];rest=[d-r for d,r in zip(den,risk)]
assert counts==[51,31,19] and risk==[15,14] and rest==[16,5]
pd.DataFrame({'group':['after_input_condition','after_operation_reference'],'n':den,'at_least_one_annual_loss_gt5':risk,'no_annual_loss_gt5':rest,'annual_loss_gt5_percent':[r/d*100 for r,d in zip(risk,den)]}).to_csv(OUT/'annual_counts_source.csv',index=False,encoding='utf-8-sig')
pd.DataFrame({'stage':['yield_floor','plus_input_condition','plus_operation_reference'],'n':counts}).to_csv(OUT/'nested_counts_source.csv',index=False,encoding='utf-8-sig')
plt.rcParams.update({'font.size':8,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.linewidth':.6})
qa={}
for lang in ['zh','en']:
    zh=lang=='zh'
    plt.rcParams['font.family']='Microsoft YaHei' if zh else 'Arial'
    fig,(a,b)=plt.subplots(2,1,figsize=(183/25.4,142/25.4))
    fig.subplots_adjust(left=.35,right=.965,top=.88,bottom=.205,hspace=.85)
    labels=['仅要求十年均产≥基线95%','再要求灌溉、施氮均不增加','再要求不超过操作参考线'] if zh else ['Ten-year mean yield\n≥95% of reference','Also: neither input increased','Also: within operation references']
    a.barh([2,1,0],counts,color=['#c7d3dd','#7f9eb7','#387CA3'],height=.58)
    a.set_yticks([2,1,0],labels);a.tick_params(axis='y',length=0,pad=8);a.set_xlim(0,57);a.set_xticks([0,10,20,30,40,50]);a.set_xlabel('策略数量' if zh else 'Number of policies',fontsize=8)
    for y,n in zip([2,1,0],counts):a.text(n+.8,y,str(n),va='center',fontsize=10,weight='bold')
    a.set_title('加入投入和操作信息，51个变为31个、19个' if zh else 'Adding input and operation conditions: 51 → 31 → 19',fontsize=9,pad=13)
    percentages=[r/d*100 for r,d in zip(risk,den)]
    b.barh([1,0],percentages,color='#C17A40',height=.55)
    b.barh([1,0],[100-v for v in percentages],left=percentages,color='#d9dfe4',height=.55)
    for i,y in enumerate([1,0]):
        v=percentages[i]
        b.text(v/2,y,f'{risk[i]}/{den[i]}\n({v:.1f}%)',ha='center',va='center',color='white',fontsize=8)
        b.text(v+(100-v)/2,y,f'{rest[i]}/{den[i]}\n({100-v:.1f}%)',ha='center',va='center',fontsize=8,color='#333333')
    b.set_yticks([1,0],['满足产量与投入条件的31个','再满足操作参考的19个'] if zh else ['Yield + input conditions\n(n = 31)','Also operation references\n(n = 19)']);b.tick_params(axis='y',length=0,pad=8)
    b.set_xlim(0,100);b.set_xticks([0,25,50,75,100]);b.set_xlabel('各集合内的比例（%）' if zh else 'Proportion within each set (%)',fontsize=8)
    b.set_title('未超操作参考线，也可能出现较大单年减产' if zh else 'Annual yield losses can remain within operation references',fontsize=9,pad=13)
    for ax,label in [(a,'a'),(b,'b')]:ax.text(-.48,1.13,label,transform=ax.transAxes,fontweight='bold',fontsize=11)
    fig.legend(handles=[Patch(facecolor='#C17A40',label='至少一年减产>5%' if zh else 'At least one annual yield loss >5%'),Patch(facecolor='#d9dfe4',label='未出现单年减产>5%' if zh else 'No annual yield loss >5%')],loc='lower center',bbox_to_anchor=(.52,.09),ncol=2,frameon=False,fontsize=7.5)
    fig.text(.52,.055,'两组为嵌套集合；比例差异不表示操作筛选导致风险增加。' if zh else 'Nested sets: the proportions do not imply that operation screening causes annual losses.',ha='center',fontsize=6.5)
    fig.text(.52,.022,'门槛为探索性参考，固定日程不排除；19个不是田间推荐名单。' if zh else 'Exploratory criteria; fixed schedules retained. The 19 policies are not a deployment shortlist.',ha='center',fontsize=6.5)
    name='conclusion3_'+lang
    for ext in ['png','pdf','svg','tiff']:
        kw={'dpi':230} if ext=='png' else ({'dpi':600,'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {})
        fig.savefig(OUT/(name+'.'+ext),**kw)
    fig.canvas.draw();renderer=fig.canvas.get_renderer();outside=[]
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text():
            bb=t.get_window_extent(renderer)
            if bb.width>0 and bb.height>0 and (bb.x0<0 or bb.y0<0 or bb.x1>fig.bbox.width or bb.y1>fig.bbox.height):outside.append(t.get_text())
    qa[lang]={'text_outside_canvas':outside};assert not outside,outside
    plt.close(fig)
(OUT/'易读版说明.md').write_text('''# 结论三：易读版

上图a直接显示三个条件下的策略数：51→31→19。产量条件为十年均产≥本站基线95%；投入条件为灌溉与施氮均不增加；操作参考为单次≤15mm灌溉事件占比≤2/3、灌溉频率≤专家1.5倍。主参照LC为记录模板、其余站为专家，同一方案自身投入用于比较。

下图b直接显示年度表现：31个中15个（48.4%）至少一年减产>5%；19个中14个（73.7%）仍有这一情况。灰色表示没有出现超过该参考幅度的单年减产，不表示已证明稳定或安全。两集合嵌套，不作因果比较；年度损失是在2014—2023当年相同基线下计算，每个策略只计一次。

结论：投入、操作和年度表现提供不同信息。满足操作参考线，不等于年度产量风险已经消失。阈值是事后探索性参考，固定日程不自动排除，19不是田间推荐名单。原图和连续指标保留在final_v2供补充材料使用，本站点汇总不代替完整分站结果。

英文图注：**Fig. X | Input, operation and annual-yield information complement ten-year yield evaluation.** a, Numbers of policies meeting nested descriptive conditions: ten-year mean yield at least 95% of the site reference (51); additionally, neither irrigation nor nitrogen input increased (31); additionally, within the small-irrigation and event-frequency references (19). b, Numbers and percentages with or without at least one annual yield loss greater than 5% over 2014–2023, relative to the corresponding annual yield of the same reference. The orange segments show 15/31 and 14/19 policies, respectively. The recorded management template is the reference at LC and the expert elsewhere. Operation references are a fraction of irrigation events ≤15 mm no greater than two-thirds and frequency no greater than 1.5 times the expert frequency. All thresholds are post-hoc exploratory; fixed schedules are retained. The sets are nested, so percentage differences do not establish a causal effect of screening. Absence of an annual loss beyond the chosen threshold does not establish prospective stability. No inferential tests are shown.
''',encoding='utf-8')
qa.update(counts=counts,risk_counts=risk,rest_counts=rest,no_new_analysis_rules=True,no_training=True,visual_review='pending')
(OUT/'quality_checks.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf-8')
files=[src,Path(__file__),ROOT/'prompts/2026-10-20_071_intuitive_revision.md']
(OUT/'source_sha256.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2),encoding='utf-8')
print(json.dumps(qa,ensure_ascii=False))
