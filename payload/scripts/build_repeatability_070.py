"""Paper repeatability panels from archived tables; no model or simulator calls."""
from pathlib import Path
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from statistics import NormalDist
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/paper_repeatability_070_20261020'
OUT.mkdir(exist_ok=False)
inputs=['results/benefit_reliability_066_20261019/primary_policy_table_80.csv','results/benefit_reliability_066_20261019/reference_real_scenarios.csv','results/conclusion_reconciliation_067_20261019/seed_repeatability_existing_rules.csv','prompts/2026-10-20_070_benefit_repeatability_figure.md']
p=pd.read_csv(ROOT/inputs[0]); refs=pd.read_csv(ROOT/inputs[1]); previous=pd.read_csv(ROOT/inputs[2]).query("reference_kind=='primary'")
sites=['SY','LC','YC','HL','FQ']; routes=['historical','augmented']
assert len(p)==80 and not p.duplicated(['site','regime','seed']).any()
assert p.groupby(['site','regime']).size().eq(8).all()
assert np.isfinite(p[['grain_yield_kg_ha','reference_yield','total_irrigation_mm','total_n_kg_ha','reference_I','reference_N']]).all().all()
for site in sites:
    ref=refs[refs.site.eq(site)].sort_values('grain_yield_kg_ha',ascending=False).iloc[0]
    q=p[p.site.eq(site)]
    assert q.reference_scenario.eq(ref.reference).all()
    for col, target in [('grain_yield_kg_ha','reference_yield'),('total_irrigation_mm','reference_I'),('total_n_kg_ha','reference_N')]:
        assert np.allclose(q[target],ref[col],rtol=0,atol=1e-8)
p['yield_pct_recomputed']=(p.grain_yield_kg_ha/p.reference_yield-1)*100
assert np.allclose(p.yield_pct_recomputed,p.yield_delta_pct,rtol=0,atol=1e-8)
p['gain_recomputed']=p.yield_pct_recomputed.ge(1)
p['saving_recomputed']=p.yield_pct_recomputed.ge(-5)&p.total_irrigation_mm.le(p.reference_I)&p.total_n_kg_ha.le(p.reference_N)&((p.total_irrigation_mm.le(.9*p.reference_I))|p.total_n_kg_ha.le(.9*p.reference_N))
assert p.gain_recomputed.eq(p.yield_gain).all() and p.saving_recomputed.eq(p.yield_preserving_saving).all()

def wilson(k,n):
    z=NormalDist().inv_cdf(.975); ph=k/n; den=1+z*z/n
    center=(ph+z*z/(2*n))/den
    half=z*math.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/den
    return max(0.,center-half),min(1.,center+half)

rows=[]
for site in sites:
    for route in routes:
        q=p[p.site.eq(site)&p.regime.eq(route)]
        gain=int(q.gain_recomputed.sum()); saving=int(q.saving_recomputed.sum()); overlap=int((q.gain_recomputed&q.saving_recomputed).sum()); k=gain+saving-overlap
        low,high=wilson(k,len(q)); old=previous[previous.site.eq(site)&previous.regime.eq(route)].iloc[0]
        assert k==old.benefit_count and np.allclose([low,high],[old.wilson_low,old.wilson_high],atol=1e-12)
        best=float(q.grain_yield_kg_ha.max()); median=float(q.grain_yield_kg_ha.median()); reference=float(q.reference_yield.iloc[0])
        gap=best-median
        assert np.isclose(gap,old.best_minus_median_kg_ha)
        rows.append(dict(site=site,route=route,n=len(q),reference=q.reference_scenario.iloc[0],reference_yield_kg_ha=reference,gain_count=gain,saving_count=saving,overlap_count=overlap,benefit_count=k,benefit_fraction=k/len(q),wilson95_low=low,wilson95_high=high,best_yield_kg_ha=best,median_yield_kg_ha=median,best_yield_delta_pct=(best/reference-1)*100,median_yield_delta_pct=(median/reference-1)*100,best_minus_median_kg_ha=gap,best_minus_median_percentage_points=gap/reference*100,worst_yield_delta_pct=float(q.yield_pct_recomputed.min())))
d=pd.DataFrame(rows)
assert d.gain_count.sum()==13 and d.saving_count.sum()==31 and d.overlap_count.sum()==1 and d.benefit_count.sum()==43
d.to_csv(OUT/'repeatability_table_10.csv',index=False,encoding='utf-8-sig')
p[['site','regime','seed','reference_scenario','reference_yield','grain_yield_kg_ha','yield_pct_recomputed','total_irrigation_mm','total_n_kg_ha','reference_I','reference_N','gain_recomputed','saving_recomputed']].to_csv(OUT/'policy_source_80.csv',index=False,encoding='utf-8-sig')
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':7,'axes.labelsize':8,'axes.titlesize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'svg.fonttype':'none','pdf.fonttype':42})
colors=['#387CA3','#C17A40']; markers=['o','^']

def export(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=240)
    fig.savefig(OUT/(name+'.pdf'))
    fig.savefig(OUT/(name+'.svg'))
    fig.savefig(OUT/(name+'.tiff'),dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    fig.canvas.draw(); renderer=fig.canvas.get_renderer(); outside=[]
    for text in fig.findobj(matplotlib.text.Text):
        if text.get_visible() and text.get_text():
            bb=text.get_window_extent(renderer)
            if bb.width>0 and bb.height>0 and (bb.x0<0 or bb.y0<0 or bb.x1>fig.bbox.width or bb.y1>fig.bbox.height): outside.append(text.get_text())
    assert not outside,outside
    plt.close(fig)
    return len(ET.parse(OUT/(name+'.svg')).findall('.//{http://www.w3.org/2000/svg}text'))

fig,(a,b)=plt.subplots(1,2,figsize=(183/25.4,108/25.4))
fig.subplots_adjust(left=.095,right=.985,bottom=.20,top=.77,wspace=.32)
plotrows=[]
for j,site in enumerate(sites):
    for k,route in enumerate(routes):
        row=d[d.site.eq(site)&d.route.eq(route)].iloc[0]; x=j+(-.17 if k==0 else .17)
        y=row.benefit_fraction*100; lo=row.wilson95_low*100; hi=row.wilson95_high*100
        a.errorbar(x,y,yerr=[[y-lo],[hi-y]],fmt=markers[k],color=colors[k],markersize=4,capsize=2,elinewidth=1,lw=0,zorder=3)
        a.annotate(f'{int(row.benefit_count)}/8',(x,y),xytext=((-6 if k==0 else 6),0),textcoords='offset points',ha=('right' if k==0 else 'left'),va='center',fontsize=6.5,color=colors[k])
        b.plot([x,x],[row.median_yield_delta_pct,row.best_yield_delta_pct],color=colors[k],lw=1.2,zorder=2)
        b.plot(x,row.median_yield_delta_pct,marker='o',color=colors[k],markersize=4,zorder=3)
        b.plot(x,row.best_yield_delta_pct,marker='D',mfc='white',mec=colors[k],mew=1,markersize=4,zorder=4)
        plotrows.append(dict(site=site,route=route,x=x,count=int(row.benefit_count),fraction_percent=y,interval_low_percent=lo,interval_high_percent=hi,best_yield_pct=row.best_yield_delta_pct,median_yield_pct=row.median_yield_delta_pct))
for ax in [a,b]:
    ax.set_xticks(range(5),sites); ax.set_xlim(-.65,4.65); ax.yaxis.grid(True,color='#e8e8e8',lw=.5,zorder=0); ax.tick_params(length=3,width=.7)
a.set_ylim(-5,105); a.set_yticks([0,25,50,75,100]); a.set_ylabel('Training runs meeting benefit criteria (%)')
b.axhline(0,ls=(0,(3,3)),color='#777777',lw=.7,zorder=1)
lo=min(0,d.median_yield_delta_pct.min()); hi=max(0,d.best_yield_delta_pct.max()); pad=(hi-lo)*.14
b.set_ylim(lo-pad,hi+pad); b.set_ylabel('Yield difference from reference (%)')
a.set_title('Benefit repeatability',pad=7); b.set_title('Highest versus median yield',pad=7)
for ax,label in [(a,'a'),(b,'b')]: ax.text(-.14,1.13,label,transform=ax.transAxes,fontweight='bold',fontsize=10)
fig.legend(handles=[Line2D([],[],color=colors[k],marker=markers[k],linestyle='None',markersize=4,label=lab) for k,lab in enumerate(['Historical-weather training','Augmented-weather training'])],loc='upper center',bbox_to_anchor=(.53,.995),frameon=False,ncol=2,fontsize=7)
b.legend(handles=[Line2D([],[],color='#444444',marker='o',linestyle='None',markersize=4,label='Median'),Line2D([],[],color='#444444',marker='D',mfc='white',linestyle='None',markersize=4,label='Highest yield')],loc='upper center',bbox_to_anchor=(.5,1.27),ncol=2,frameon=False,fontsize=6.5,handletextpad=.4,columnspacing=1.1)
fig.text(.54,.075,'n = 8 training runs per site and route; policies evaluated over 2014–2023.',ha='center',fontsize=6.5)
fig.text(.54,.035,'a: Wilson 95% intervals. b: descriptive summaries; highest yield is not overall-optimal benefit.',ha='center',fontsize=6.2)
svgtexts=export(fig,'benefit_repeatability')
pd.DataFrame(plotrows).to_csv(OUT/'figure_source_10.csv',index=False,encoding='utf-8-sig')

cells=[]
for row in d.itertuples():
    cells.append([row.site,'Hist.' if row.route=='historical' else 'Aug.',str(row.gain_count),str(row.saving_count),str(row.overlap_count),f'{row.benefit_count}/8',f'{row.wilson95_low*100:.1f}–{row.wilson95_high*100:.1f}',f'{row.best_yield_delta_pct:+.2f}',f'{row.median_yield_delta_pct:+.2f}'])
fig,ax=plt.subplots(figsize=(183/25.4,102/25.4));fig.subplots_adjust(left=.025,right=.975,top=.9,bottom=.16);ax.axis('off')
tbl=ax.table(cellText=cells,colLabels=['Site','Route','Gain\nn','Saving\nn','Overlap\nn','Union\nn / 8','Wilson 95%\ninterval (%)','Highest yield\nchange (%)','Median yield\nchange (%)'],cellLoc='center',colWidths=[.065,.085,.075,.075,.08,.08,.15,.145,.145],bbox=[0,0,1,1])
tbl.auto_set_font_size(False);tbl.set_fontsize(6.5)
for (rr,cc),cell in tbl.get_celld().items():
    cell.set_linewidth(.35);cell.set_edgecolor('#c6c6c6')
    if rr==0: cell.set_facecolor('#eaf0f4');cell.set_text_props(weight='bold');cell.set_height(cell.get_height()*1.3)
    elif rr%4 in [1,2]:cell.set_facecolor('#f6f7f8')
fig.text(.5,.955,'Training-repeat benefit counts and yield summaries',ha='center',fontsize=9)
fig.text(.5,.09,'Gain and saving criteria are exploratory; overlap is subtracted from the union.',ha='center',fontsize=6.5)
fig.text(.5,.045,'Reference: recorded template at LC; expert at other sites. Each policy uses its ten-year mean.',ha='center',fontsize=6.5)
tabletexts=export(fig,'repeatability_table')

lines=['# 结论二：收益重复性与最高产量的代表性','', '## 核心结论','', '部分站点能够在多次训练中获得收益，但出现比例因站点和路线而异；最高产量不能代替整组表现。这里的“收益”包括两种不同类型，须结合下表理解，不等于田间成功。','', '|站点|路线|增产型|节资型|重叠|收益并集/8|Wilson 95%区间|最高产量变化率|中位产量变化率|最高减中位 kg/ha|','|---|---|---|---|---|---|---|---|---|---|']
for row in d.itertuples():
    lines.append(f'|{row.site}|'+('历史' if row.route=='historical' else '增强')+f'|{row.gain_count}|{row.saving_count}|{row.overlap_count}|{row.benefit_count}/8|{100*row.wilson95_low:.1f}–{100*row.wilson95_high:.1f}%|{row.best_yield_delta_pct:+.3f}%|{row.median_yield_delta_pct:+.3f}%|{row.best_minus_median_kg_ha:.2f}|')
lines+=['','## 读图与结果','', 'a中点为满足既定收益条件的训练比例，误差线为Wilson双侧95%区间，数字为次数/8。LC两路线均6/8，YC为0/8与1/8；SY和HL均由6/8变4/8，FQ均5/8。这些是当前队列描述，不是显著差异检验。','', 'b中实心圆为组内中位产量，空心菱形为最高产量；同组竖线表示差距，不是时间线或配对检验。最高产量不是综合收益最优。YC最高产量与组中位数相差约1640—1651 kg/ha，不能据最好结果概括整组；LC最高和中位产量均显示更高产的方向，仍需结合前图的追加灌溉解释。','', '## 中文图注','', '**图X｜所测试PPO体系的收益重复比例与最高产量的代表性。** a，每个站点每条训练路线8次训练中满足收益条件的比例，标注为次数/8；误差线为Wilson双侧95%区间。b，各组最高产量及产量中位数相对本站主参照的变化率，连接线表示二者差距，零虚线表示与参照产量相同。每个策略均以2014—2023十年均值评价。主参照为专家与记录模板中十年均产较高的实际方案：LC为记录模板，其余四站为专家。增产型定义为均产较参照增加≥1%；节资型定义为均产损失≤5%，灌溉和施氮均不增加且至少一项节省≥10%；并集扣除两类重叠。阈值为事后固定的探索性条件，不含操作标记筛除，固定日程只作标签。区间是在固定年份、当前配置下将训练重复视为独立二项试验的近似；不代表未来天气或田间成功概率，未计入年份不确定性。b为描述性汇总，无误差线或显著性检验。增强路线跨站处理不同，不能合并为统一因果效应；非YC运行时合同仍待完整核实。','', '## English caption','', '**Fig. X | Repeatability of simulated benefits and representativeness of the highest-yield policy.** a, Fraction of eight training runs per site and route meeting the exploratory benefit criteria; labels show counts and error bars indicate two-sided Wilson 95% intervals. b, Highest and median policy yields expressed as percentage differences from the site reference; connecting segments show their separation, not temporal trajectories or paired-seed effects. Each policy is evaluated by its mean over 2014–2023. The reference is the higher-yielding actual expert or recorded-template schedule, selected by ten-year mean yield: the recorded template at LC and the expert elsewhere. A policy meets the gain criterion if mean yield increases by at least 1%, or the resource-saving criterion if yield loss is no greater than 5%, neither irrigation nor nitrogen input increases, and at least one input decreases by at least 10%. Counts use the union of these categories, subtracting overlap. These are post-hoc exploratory criteria; operation flags are not exclusions. Wilson intervals use an independent-training binomial approximation conditional on the fixed evaluation years and settings, not prospective deployment probabilities. Panel b is descriptive. Highest yield does not establish the best overall management benefit.','', '## 数值与版本检查','', '重算80策略的收益类型、逐组重叠与并集、Wilson区间、最高/中位产量；与067已有计数和区间、最高减中位差值核对一致。总计13个增产型、31个节资型、重叠1、并集43。完整表另含最低产量变化率和百分点差距。输入SHA256、绘图源数据和脚本保留。无新增训练、DSSAT模拟或模型反序列化。图为183mm宽候选正文图，目标期刊尚未指定。']
(OUT/'结论二_数字表与图注.md').write_text('\n'.join(lines),encoding='utf-8')
qa=dict(policies=80,cohorts=10,n_per_cohort=8,totals=dict(gain=13,saving=31,overlap=1,union=43),wilson_matches_previous=True,best_median_matches_previous=True,reference_verified=True,all_text_within_canvas=True,svg_editable_text_main=svgtexts,svg_editable_text_table=tabletexts,visual_review='pending separate visual review',no_training=True,no_simulation=True,no_model_loading=True,figure_mm=[183,108])
(OUT/'quality_checks.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf-8')
hashes={v:hashlib.sha256((ROOT/v).read_bytes()).hexdigest() for v in inputs};hashes['scripts/build_repeatability_070.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(OUT/'source_sha256.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
print(json.dumps(qa,ensure_ascii=False))
