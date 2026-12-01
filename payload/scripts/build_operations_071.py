"""Describe operation attributes and annual downside using cached evaluation data."""
from pathlib import Path
import hashlib,json
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/paper_operations_071_20261020/final_v2'
OUT.mkdir(exist_ok=False)
inputs=['results/benefit_reliability_066_20261019/primary_policy_table_80.csv','results/benefit_reliability_066_20261019/annual_2400_reference_comparisons.csv','results/benefit_reliability_066_20261019/reference_real_scenarios.csv','results/conclusion_reconciliation_067_20261019/yield_only_start_descriptive_funnel.csv','prompts/2026-10-20_071_operations_annual_risk.md']
p=pd.read_csv(ROOT/inputs[0]);annual=pd.read_csv(ROOT/inputs[1]).query("reference_kind=='primary'").copy();refs=pd.read_csv(ROOT/inputs[2]);old=pd.read_csv(ROOT/inputs[3])
keys=['site','regime','seed'];sites=['SY','LC','YC','HL','FQ'];colors=dict(zip(sites,['#387CA3','#C17A40','#8376AD','#268D83','#A45868']))
assert len(p)==80 and not p.duplicated(keys).any()
assert len(annual)==800 and not annual.duplicated(keys+['year']).any()
assert annual.groupby(keys).size().eq(10).all()
assert annual.year.between(2014,2023).all()
for site in sites:
    ref=refs[refs.site.eq(site)].sort_values('grain_yield_kg_ha',ascending=False).iloc[0]
    q=p[p.site.eq(site)];assert q.reference_scenario.eq(ref.reference).all()
    assert annual.loc[annual.site.eq(site),'reference_scenario'].eq(ref.reference).all()
    for col,base in [('grain_yield_kg_ha','reference_yield'),('total_irrigation_mm','reference_I'),('total_n_kg_ha','reference_N')]: assert np.allclose(q[base],ref[col])
p['N1']=p.yield_delta_pct.ge(-5-1e-8)
p['N2']=p.N1&p.total_irrigation_mm.le(p.reference_I)&p.total_n_kg_ha.le(p.reference_N)
p['small_flag']=p.small_15mm_fraction.gt(2/3)
p['frequency_flag']=p.frequency_ratio_expert.gt(1.5)
p['N3']=p.N2&~p.small_flag&~p.frequency_flag
assert p.small_flag.eq(p.small_share_above_two_thirds).all()
assert p.frequency_flag.eq(p.frequency_above_1p5_expert).all()
astat=annual.groupby(keys).agg(recomputed_worst_pct=('yield_delta_pct','min'),annual_loss_gt5_count=('yield_delta_pct',lambda v:int(v.lt(-5).sum())),annual_nonnegative_count=('yield_delta_pct',lambda v:int(v.ge(0).sum())))
worst=annual.loc[annual.groupby(keys).yield_delta_pct.idxmin(),keys+['year']].rename(columns={'year':'recomputed_worst_year'})
p=p.merge(astat,on=keys,validate='one_to_one').merge(worst,on=keys,validate='one_to_one')
assert np.allclose(p.recomputed_worst_pct,p.worst_year_yield_delta_pct)
assert p.recomputed_worst_year.eq(p.worst_year).all()
p['has_annual_loss_gt5']=p.annual_loss_gt5_count.gt(0)
rows=[]
for site in sites:
    q=p[p.site.eq(site)]; n2=q[q.N2];n3=q[q.N3];saved=old[old.site.eq(site)].iloc[0]
    assert [int(q.N1.sum()),int(q.N2.sum()),int(q.N3.sum())]==[saved.N1_yield_ge_95pct,saved.N2_neither_input_increased,saved.N3_no_small_or_frequency_flag]
    rows.append(dict(site=site,n_policies=len(q),N1=int(q.N1.sum()),N2=len(n2),N3=len(n3),removed_by_input_condition=int(q.N1.sum()-q.N2.sum()),removed_by_operation_reference=int(q.N2.sum()-q.N3.sum()),N2_small_flags=int(n2.small_flag.sum()),N2_frequency_flags=int(n2.frequency_flag.sum()),N2_fixed=int(n2.fixed_full_sequence.sum()),N3_fixed=int(n3.fixed_full_sequence.sum()),N2_with_annual_loss_gt5=int(n2.has_annual_loss_gt5.sum()),N3_with_annual_loss_gt5=int(n3.has_annual_loss_gt5.sum()),N2_worst_annual_pct=float(n2.recomputed_worst_pct.min()) if len(n2) else np.nan))
s=pd.DataFrame(rows);q=p[p.N2].copy();n3=p[p.N3]
assert [int(p.N1.sum()),len(q),len(n3),int(n3.fixed_full_sequence.sum())]==[51,31,19,7]
assert q.irrigation_events_total.gt(0).all()
assert (q.small_flag|q.frequency_flag).sum()==12
p.to_csv(OUT/'policy_analysis_80.csv',index=False,encoding='utf-8-sig');q.to_csv(OUT/'N2_policy_details_31.csv',index=False,encoding='utf-8-sig');annual.to_csv(OUT/'annual_source_800.csv',index=False,encoding='utf-8-sig');s.to_csv(OUT/'site_counts_5.csv',index=False,encoding='utf-8-sig')

plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':7,'axes.labelsize':7.5,'axes.titlesize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'pdf.fonttype':42,'svg.fonttype':'none'})
fig=plt.figure(figsize=(183/25.4,164/25.4));gs=fig.add_gridspec(2,2,height_ratios=[.85,1],left=.095,right=.975,bottom=.13,top=.91,hspace=.69,wspace=.30)
a=fig.add_subplot(gs[0,:]);b=fig.add_subplot(gs[1,0]);c=fig.add_subplot(gs[1,1])
for k,(col,label,color) in enumerate([('N1','N1: yield floor','#c7c7c7'),('N2','N2: + input condition','#888888'),('N3','N3: + operation references','#3b3b3b')]):
    bars=a.bar(np.arange(5)+(k-1)*.23,s[col],width=.21,label=label,color=color)
    a.bar_label(bars,padding=2,fontsize=7)
a.set_xticks(range(5),sites);a.set_ylim(0,18);a.set_yticks([0,4,8,12,16]);a.set_ylabel('Number of policies (out of 16)');a.set_title('Adding information changes the comparison set: 51 → 31 → 19',pad=9)
a.legend(loc='upper center',bbox_to_anchor=(.50,1.02),ncol=3,frameon=False,fontsize=6.5)
a.set_axisbelow(True);a.yaxis.grid(True,color='#eeeeee',lw=.45)

def aggregate(x,y):
    group=q.groupby(['site','fixed_full_sequence',x,y],dropna=False).size().reset_index(name='n')
    assert group.n.sum()==31
    return group
q['small_fraction_pct']=q.small_15mm_fraction*100
g_b=aggregate('small_fraction_pct','frequency_ratio_expert');g_c=aggregate('yield_delta_pct','recomputed_worst_pct')
def points(ax,g,x,y):
    for row in g.to_dict('records'):
        ax.scatter(row[x],row[y],s=18*row['n'],facecolor='white' if row['fixed_full_sequence'] else colors[row['site']],edgecolor=colors[row['site']],lw=.9,zorder=3)
        if row['n']>1: ax.annotate('×'+str(row['n']),(row[x],row[y]),xytext=(5,4),textcoords='offset points',fontsize=6,color=colors[row['site']],zorder=4)
points(b,g_b,'small_fraction_pct','frequency_ratio_expert')
b.axvline(100*2/3,color='#777777',ls=(0,(3,3)),lw=.75);b.axhline(1.5,color='#777777',ls=(0,(3,3)),lw=.75)
b.set_xlim(-7,108);b.set_ylim(0,2.35);b.set_xticks([0,25,50,75,100]);b.set_ylabel('Irrigation-event frequency / expert');b.set_xlabel('Irrigation events ≤15 mm (%)');b.set_title('Operation attributes within N2 (n = 31)',pad=7)
points(c,g_c,'yield_delta_pct','recomputed_worst_pct')
c.axhline(-5,color='#777777',ls=(0,(3,3)),lw=.75);c.axhline(0,color='#aaaaaa',lw=.5);c.set_xlim(-5.5,2.3);c.set_ylim(min(-35,float(q.recomputed_worst_pct.min())-4),4)
c.set_xticks([-5,-2.5,0,2]);c.set_ylabel('Worst annual yield difference (%)');c.set_xlabel('Ten-year mean yield difference (%)');c.set_title('Average versus worst year within N2',pad=7)
c.text(.98,.10,'FQ: 9/10 worst years in 2018*',transform=c.transAxes,ha='right',fontsize=6,color=colors['FQ'])
for ax,label in [(a,'a'),(b,'b'),(c,'c')]:
    ax.text(-.10,1.13,label,transform=ax.transAxes,fontweight='bold',fontsize=10)
    ax.tick_params(length=3,width=.65)
sitehandles=[Line2D([],[],marker='o',color=colors[site],linestyle='None',markersize=4,label=site) for site in sites]
fig.legend(handles=sitehandles+[Line2D([],[],marker='o',mfc='white',mec='#444444',linestyle='None',markersize=4,label='Fixed schedule')],loc='upper center',bbox_to_anchor=(.54,.555),ncol=6,frameon=False,fontsize=6.5,columnspacing=1.1,handletextpad=.35)
fig.text(.53,.065,'b–c: filled = non-identical schedules; open = fixed. Overlaps: area scales with count; labels show ×n.',ha='center',fontsize=6.1)
fig.text(.53,.035,'Thresholds are exploratory references. *2018 uses corrected FQ input; N3 is not a deployment shortlist.',ha='center',fontsize=6.1)
# Keep duplicate-count annotations legible without moving scientific coordinates.
fig.canvas.draw()
for ax in [b,c]:
    occupied=[]
    for txt in ax.texts:
        if not isinstance(txt,matplotlib.text.Annotation):continue
        for offset in [(6,5),(6,-11),(-18,5),(-18,-11),(16,16),(-24,16),(16,-20),(-24,-20)]:
            txt.set_position(offset)
            bb=txt.get_window_extent(fig.canvas.get_renderer()).expanded(1.1,1.15)
            if not any(bb.overlaps(other) for other in occupied):
                occupied.append(bb);break
base=OUT/'operations_and_annual_risk'
for ext in ['png','pdf','svg','tiff']:
    kw={'dpi':240} if ext=='png' else ({'dpi':600,'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {})
    fig.savefig(str(base)+'.'+ext,**kw)
fig.canvas.draw();ren=fig.canvas.get_renderer();outside=[]
for txt in fig.findobj(matplotlib.text.Text):
    if txt.get_visible() and txt.get_text():
        bb=txt.get_window_extent(ren)
        if bb.width>0 and bb.height>0 and (bb.x0<0 or bb.y0<0 or bb.x1>fig.bbox.width or bb.y1>fig.bbox.height):outside.append(txt.get_text())
assert not outside,outside
plt.close(fig)
g_b.to_csv(OUT/'panel_b_aggregated_source.csv',index=False,encoding='utf-8-sig');g_c.to_csv(OUT/'panel_c_aggregated_source.csv',index=False,encoding='utf-8-sig')
annual_n2=int(q.has_annual_loss_gt5.sum());annual_n3=int(n3.has_annual_loss_gt5.sum())
fq=q[q.site.eq('FQ')];assert len(fq)==10 and fq.recomputed_worst_year.eq(2018).sum()==9
lines=['# 结论三：加入投入、操作与年度信息后的评价变化','','## 一、可复核的结果','','|站点|仅产量条件N1|加入投入N2|加入操作参考N3|N3内固定日程|N2中至少一年减产>5%|N3中至少一年减产>5%|','|---|---|---|---|---|---|---|']
for row in s.itertuples():lines.append(f'|{row.site}|{row.N1}|{row.N2}|{row.N3}|{row.N3_fixed}|{row.N2_with_annual_loss_gt5}|{row.N3_with_annual_loss_gt5}|')
lines += [f'|合计|51|31|19|7|{annual_n2}|{annual_n3}|','', '1. **投入信息改变集合：51→31。** 80策略中51个十年均产≥主参照95%；再要求灌溉和施氮均不增加，剩31个，减少20个。LC原有13个满足产量条件，但均未同时满足投入条件；此处不能把追加灌溉的LC增产称为没有价值，只能说不属于两项投入均不增加的集合。','', '2. **操作信息继续区分策略：31→19。** 31个中12个超过小灌占比或灌溉频率至少一条参考线。19个未超两线的策略中7个固定日程，仍保留。探索性参考不能等同农学不可行，集合缩小也不是方法改善了策略。', '', f'3. **均值接近基线不保证每年接近。** 31个满足十年产量与投入条件的策略中，{annual_n2}个至少有一年产量低于当年同一基线超过5%；19个未超操作参考线的策略中仍有{annual_n3}个。年度−5%仅作本轮描述性风险参考，不加入原有筛选条件。这些策略内年度观察不能当成独立训练样本。','', '4. **年度差异具有站点和输入依赖。** FQ的10个N2策略中9个最差年为2018，使用修订后的输入；不能将该年度结果泛化为普遍田间损失。逐个策略的年份、最差差值及年度减产次数均列在31策略明细。', '', '## 二、结论建议','', '**仅报告十年产量不足以完整评价所测试PPO体系：加入投入与操作信息后，满足条件的策略集合由51个缩小至31个和19个；同时，部分十年均产接近基线且节资的策略仍有较大的单年减产。应联合报告产量、投入、操作连续指标和年度表现。**','', '这是一套事后探索性描述，不证明阈值具有普适农学有效性，不把固定日程判为失败，也不把19个策略推荐部署。','', '## 三、中文图注','', '**图X｜投入、操作特征和年度表现为产量评价提供的补充信息。** a，逐站嵌套集合：N1为十年平均产量≥主参照95%；N2在N1上增加灌溉与施氮均不增加；N3在N2上增加小灌≤15mm事件占比≤2/3且灌溉频率≤专家1.5倍。每站16个策略，合计51、31、19个。固定日程不作排除条件。b，N2全部31策略的灌溉事件小灌占比与相对专家灌溉频率；虚线为探索性操作参考。c，同一31策略的十年均产相对变化与2014—2023最差单年相对变化；虚线为年度−5%描述性参考，不作为额外筛选。主参照是专家和记录模板中十年均产较高的实际方案，LC为模板、其余为专家；年度差值以同一方案各年的产量计算。颜色表示站点，空心表示十年完整动作序列相同，实心表示不完全相同；后者不证明有实际天气响应能力。同站、同固定标签和相同坐标的策略合并，面积与数量成正比，×n显示重复数；无横纵抖动。不同分组也可能重叠。FQ中9/10个N2策略最差年为修订输入后的2018。各面板均为描述性，无统计检验、误差线或置信区间；阈值事后固定，N3不是田间推荐名单。','', '## 四、English caption','', '**Fig. X | Resource inputs, operation attributes and annual outcomes complement yield-based evaluation.** a, Nested descriptive sets for each site (16 policies): N1, ten-year mean yield at least 95% of the reference; N2, N1 with neither irrigation nor nitrogen input increased; N3, N2 with the fraction of irrigation events ≤15 mm no greater than two-thirds and event frequency no greater than 1.5 times the expert frequency. Totals are 51, 31 and 19 policies. b, Irrigation-operation attributes of all 31 N2 policies; dashed lines indicate exploratory references. c, Ten-year mean yield differences versus the worst annual difference for the same policies. Annual differences use the corresponding annual yield of the same site reference, not the ten-year reference yield; the dashed −5% line is descriptive and adds no exclusion criterion. The recorded template is the reference at LC and the expert elsewhere. Open markers indicate identical complete action schedules across the ten years; filled markers indicate non-identical schedules, which do not establish weather responsiveness. Identical coordinates within each site and schedule label are combined, with marker area proportional to count and multiplicities annotated. Cross-group overlaps may remain. Nine of the ten N2 policies at FQ have their worst year in 2018, using corrected inputs. All panels are descriptive; operation thresholds are post-hoc exploratory references, and N3 is not a deployment shortlist.','', '## 五、来源与执行范围','', '源表及其SHA256、80策略分析表、800主参照年度行、31策略明细、5站计数与绘图聚合坐标均保存。已对照067核对51/31/19以及7个固定日程；最差年度数值与年份重新从800年度记录计算并对照066一致。图为183mm宽，SVG/PDF文字保留，PNG预览及600dpi压缩TIFF一并保存。未新增训练或模拟。四站运行时合同和校验绑定仍是独立未闭合任务。']
(OUT/'结论三_数据分析与图注.md').write_text('\n'.join(lines),encoding='utf-8')
qa=dict(policies=80,annual_rows=800,annual_rows_per_policy=10,N1=51,N2=31,N3=19,fixed_among_N3=7,operation_flags_among_N2=12,N2_with_annual_loss_gt5=annual_n2,N3_with_annual_loss_gt5=annual_n3,worst_year_and_values_verified=True,panel_b_weight=int(g_b.n.sum()),panel_c_weight=int(g_c.n.sum()),all_text_within_canvas=True,svg_text_elements=len(ET.parse(str(base)+'.svg').findall('.//{http://www.w3.org/2000/svg}text')),visual_review='pending',training=False,simulation=False,model_loading=False)
(OUT/'quality_checks.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf-8')
hashes={v:hashlib.sha256((ROOT/v).read_bytes()).hexdigest() for v in inputs};hashes['scripts/build_operations_071.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(OUT/'source_sha256.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
print(json.dumps(qa,ensure_ascii=False));print(s.to_string(index=False))
