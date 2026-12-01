"""Execute prompt 069 from cached tables only; no simulation or model loading."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/paper_core_069_20261020'
OUT.mkdir(exist_ok=False)
INPUTS = [
 'results/benefit_reliability_066_20261019/primary_policy_table_80.csv',
 'results/benefit_reliability_066_20261019/reference_real_scenarios.csv',
 'results/conclusion_reconciliation_067_20261019/seed_repeatability_existing_rules.csv',
 'prompts/2026-10-20_069_paper_core_table_figure.md',
]
p = pd.read_csv(ROOT/INPUTS[0])
refs = pd.read_csv(ROOT/INPUTS[1])
r = pd.read_csv(ROOT/INPUTS[2]).query("reference_kind == 'primary'")
SITES = ['SY','LC','YC','HL','FQ']
ROUTES = ['historical','augmented']
checks = {}
assert len(p)==80 and not p.duplicated(['site','regime','seed']).any()
assert p.groupby(['site','regime']).size().eq(8).all()
assert np.isfinite(p[['grain_yield_kg_ha','total_irrigation_mm','total_n_kg_ha','reference_yield','reference_I','reference_N']]).all().all()
for site in SITES:
    ref = refs[refs.site.eq(site)].sort_values('grain_yield_kg_ha',ascending=False).iloc[0]
    q = p[p.site.eq(site)]
    assert q.reference_scenario.eq(ref.reference).all()
    for col, target in [('grain_yield_kg_ha','reference_yield'),('total_irrigation_mm','reference_I'),('total_n_kg_ha','reference_N')]:
        assert np.allclose(q[target], ref[col],atol=1e-8,rtol=0)
for raw, ref, delta in [('grain_yield_kg_ha','reference_yield','yield_delta_kg_ha'),('total_irrigation_mm','reference_I','I_delta_mm'),('total_n_kg_ha','reference_N','N_delta_kg_ha')]:
    error = float(np.abs(p[raw]-p[ref]-p[delta]).max())
    assert error < 1e-7
    checks[delta+'_max_error'] = error
gain = p.yield_delta_pct.ge(1)
saving = p.yield_delta_pct.ge(-5)&p.I_delta_mm.le(0)&p.N_delta_kg_ha.le(0)&(p.I_delta_pct.le(-10)|p.N_delta_pct.le(-10))
assert (gain==p.yield_gain).all() and (saving==p.yield_preserving_saving).all()
p['benefit_recomputed'] = gain|saving
p['operation_flag_only'] = p.small_share_above_two_thirds|p.frequency_above_1p5_expert

rows=[]
for site in SITES:
    for route in ROUTES:
        q=p[p.site.eq(site)&p.regime.eq(route)]
        rr=r[r.site.eq(site)&r.regime.eq(route)].iloc[0]
        assert int(q.benefit_recomputed.sum())==rr.benefit_count
        row=dict(site=site,route=route,n=len(q),reference=q.reference_scenario.iloc[0],reference_yield=q.reference_yield.iloc[0],reference_I=q.reference_I.iloc[0],reference_N=q.reference_N.iloc[0])
        for col in ['grain_yield_kg_ha','total_irrigation_mm','total_n_kg_ha','yield_delta_kg_ha','I_delta_mm','N_delta_kg_ha','small_15mm_fraction','frequency_ratio_expert']:
            for stat in ['mean','median','min','max']:
                row[col+'_'+stat]=float(getattr(q[col],stat)())
        row.update(gain_count=int(q.yield_gain.sum()),saving_count=int(q.yield_preserving_saving.sum()),overlap_count=int((q.yield_gain&q.yield_preserving_saving).sum()),benefit_count=int(q.benefit_recomputed.sum()),benefit_wilson_low=rr.wilson_low,benefit_wilson_high=rr.wilson_high,small_share_flag_count=int(q.small_share_above_two_thirds.sum()),frequency_flag_count=int(q.frequency_above_1p5_expert.sum()),operation_flag_count=int(q.operation_flag_only.sum()),fixed_schedule_label_count=int(q.fixed_full_sequence.sum()))
        rows.append(row)
summary=pd.DataFrame(rows)
summary.to_csv(OUT/'main_table_10_cohorts.csv',index=False,encoding='utf-8-sig')
sourcecols=['site','regime','seed','reference_scenario','grain_yield_kg_ha','total_irrigation_mm','total_n_kg_ha','reference_yield','reference_I','reference_N','yield_delta_kg_ha','I_delta_mm','N_delta_kg_ha']
p[sourcecols].sort_values(['site','regime','seed']).to_csv(OUT/'figure_source_80_policies.csv',index=False,encoding='utf-8-sig')

plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':7,'axes.labelsize':7,'xtick.labelsize':6.5,'ytick.labelsize':6.5,'axes.titlesize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'svg.fonttype':'none','pdf.fonttype':42})
colors=['#387CA3','#C17A40']
markers=['o','^']
fig,axs=plt.subplots(3,5,figsize=(183/25.4,150/25.4),sharey='row')
fig.subplots_adjust(left=.115,right=.985,bottom=.12,top=.885,hspace=.26,wspace=.17)
metrics=[('yield_delta_kg_ha','Yield difference\n(kg ha$^{-1}$)'),('I_delta_mm','Irrigation difference\n(mm)'),('N_delta_kg_ha','N application difference\n(kg N ha$^{-1}$)')]
plotted=[]
for row,(metric,label) in enumerate(metrics):
    v=p[metric].to_numpy()
    lo,hi=min(0,float(v.min())),max(0,float(v.max()))
    pad=max((hi-lo)*.12,1)
    for col,site in enumerate(SITES):
        ax=axs[row,col]
        ax.set_ylim(lo-pad,hi+pad)
        ax.axhline(0,color='#858585',lw=.65,ls=(0,(3,3)),zorder=1)
        ax.yaxis.grid(True,color='#e8e8e8',lw=.45,zorder=0)
        for k,route in enumerate(ROUTES):
            q=p[p.site.eq(site)&p.regime.eq(route)].sort_values([metric,'seed'])
            # Offsets reveal ties; their horizontal position has no statistical meaning.
            x=k+np.linspace(-.17,.17,len(q))
            ax.scatter(x,q[metric],s=15,marker=markers[k],color=colors[k],edgecolor='white',linewidth=.35,zorder=3)
            med=float(q[metric].median())
            ax.plot([k-.23,k+.23],[med,med],color='#222222',lw=1.2,zorder=4)
            for xx,(_,item) in zip(x,q.iterrows()):
                plotted.append(dict(panel=f'{row}_{col}',site=site,regime=route,seed=int(item.seed),metric=metric,x=float(xx),value=float(item[metric]),median=med,ymin=lo-pad,ymax=hi+pad))
        ax.set_xlim(-.48,1.48)
        ax.set_xticks([0,1])
        ax.set_xticklabels(['Hist.','Aug.'] if row==2 else [])
        ax.tick_params(axis='both',length=2.5,width=.6)
        if col==0: ax.set_ylabel(label)
        if row==0: ax.set_title(site+'\n'+('Recorded template' if site=='LC' else 'Expert'),fontsize=7.5,pad=7)
        ax.text(.015,.96,chr(97+row*5+col),transform=ax.transAxes,weight='bold',fontsize=8,va='top')
fig.legend(handles=[Line2D([],[],marker=markers[k],color=colors[k],linestyle='None',markersize=4,label=lab) for k,lab in enumerate(['Historical-weather training','Augmented-weather training'])]+[Line2D([],[],color='#222222',lw=1.2,label='Median')],loc='upper center',bbox_to_anchor=(.55,.993),ncol=3,frameon=False,fontsize=7,columnspacing=1.4,handletextpad=.5)
fig.text(.55,.045,'Each point: one trained policy averaged over 2014–2023; n = 8 per route.',ha='center',fontsize=6.5)
base=OUT/'core_80_policies'
fig.savefig(str(base)+'.png',dpi=220)
fig.savefig(str(base)+'.pdf')
fig.savefig(str(base)+'.svg')
fig.savefig(str(base)+'.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
fig.canvas.draw()
renderer=fig.canvas.get_renderer()
outside=[]
for item in fig.findobj(matplotlib.text.Text):
    if item.get_visible() and item.get_text():
        box=item.get_window_extent(renderer)
        if box.width>0 and box.height>0 and (box.x0<0 or box.y0<0 or box.x1>fig.bbox.width or box.y1>fig.bbox.height):
            outside.append(item.get_text())
plt.close(fig)
pd.DataFrame(plotted).to_csv(OUT/'plotted_points_240.csv',index=False,encoding='utf-8-sig')
assert len(plotted)==240 and not outside, outside
assert all(t['ymin']<t['value']<t['ymax'] for t in plotted)

md=['# 论文主表与核心图（069）','', '## 主表：各路线十年均值与收益重复数','', '|站点|路线|产量 kg/ha|产量差 kg/ha|灌溉 mm（差值）|施氮 kg N/ha（差值）|增产型/节资型|收益并集/8（Wilson 95%区间）|小灌/高频/固定数|','|---|---|---|---|---|---|---|---|---|']
for x in summary.itertuples():
    md.append(f'|{x.site}|'+('历史' if x.route=='historical' else '增强')+f'|{x.grain_yield_kg_ha_mean:.1f}|{x.yield_delta_kg_ha_mean:+.1f}|{x.total_irrigation_mm_mean:.1f}（{x.I_delta_mm_mean:+.1f}）|{x.total_n_kg_ha_mean:.1f}（{x.N_delta_kg_ha_mean:+.1f}）|{x.gain_count}/{x.saving_count}|{x.benefit_count}/8（{100*x.benefit_wilson_low:.1f}–{100*x.benefit_wilson_high:.1f}%）|{x.small_share_flag_count}/{x.frequency_flag_count}/{x.fixed_schedule_label_count}|')
md += ['', '差值为PPO减本站主参照。LC采用记录模板，其他站采用专家；水氮参照使用同一实际方案。主表为组均值，图中的短横线为组中位数。小灌/高频/固定数可重叠，不能相加作为问题策略数。', '', '## 中文图注', '', '**图X｜五站全部PPO策略的产量与水氮投入相对参照变化。** a–e为产量差，f–j为灌溉差，k–o为施氮差。每个点代表一个训练所得模型在2014—2023年的十年均值；每站每路线8个模型，共80个。同一模型在三行分别出现，共240个绘图点。圆形为历史天气训练，三角形为增强天气训练；黑色短横线为各组中位数，虚线为参照零差。横向错位仅用于显示重合点，不表示额外变量；同编号seed没有连线。五站同一指标使用相同纵轴范围。输入负差表示投入减少，产量负差表示减产；不据此单独判断综合收益。两路线均在历史验证窗口评价，五站增强处理不同，且非YC运行时合同仍待完整核实；不进行跨站合并因果解释。图为描述性展示，无显著性检验、误差线或置信区间。', '', '## English caption', '', '**Fig. X | Yield and resource-input differences for all trained PPO policies across five sites.** Panels a–e show grain-yield differences, f–j irrigation differences, and k–o nitrogen-input differences. Each point represents one policy averaged over the historical evaluation years 2014–2023 (eight training runs per route and site; 80 policies). Black horizontal segments indicate medians. Dashed lines denote zero difference from the site reference: the recorded management template at LC and the expert schedule at the other sites, selected by the higher ten-year mean yield. The same reference supplies both water and nitrogen inputs. Horizontal offsets reveal overlapping observations and carry no analytical meaning; equally numbered seeds are not paired. Axis limits are shared within each metric. The figure is descriptive, without inferential error bars or significance tests. Augmentation procedures differ among sites; route contrasts are conditional on the recorded experimental settings.', '', '## 评价定义与解释边界', '', '增产型：十年均产≥主参照101%；节资型：均产≥主参照95%、水氮均不增加且至少一项减少10%；并集去除重叠。小灌参考为≤15 mm事件占比>2/3，高频参考为灌溉次数>专家1.5倍。固定日程只作标签。均为既有事后探索性定义，不是预注册或田间适用性判定。Wilson区间是固定验证窗口下训练重复比例的探索性描述，不是未来部署成功率。', '', '## 核对与后续', '', '已核对80个唯一策略、10组各8个、主参照选择、三项差值、收益计数、中位数与绘图点数。图无裁轴、无隐藏点；矢量文件保留文字。未新增训练或模拟，也未完成四站运行时合同或五站校验绑定；后两项仍是下一步任务。尚未指定目标期刊，本输出为正文候选图，不声称通过特定期刊最终格式审查。']
(OUT/'主表与图注.md').write_text('\n'.join(md),encoding='utf-8')
checks.update(n_policies=80,n_cohorts=10,n_per_cohort=8,n_plotted_points=240,text_outside_canvas=outside,gain_count=int(gain.sum()),saving_count=int(saving.sum()),benefit_union=int((gain|saving).sum()),figure_mm=[183,150],backend='Python/matplotlib',training=False,simulation=False,model_deserialization=False,visual_review='pending',python=sys.executable)
(OUT/'quality_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
hashes={v:hashlib.sha256((ROOT/v).read_bytes()).hexdigest() for v in INPUTS}
hashes['scripts/build_paper_core_069.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(OUT/'input_sha256.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
print(json.dumps(checks,ensure_ascii=False))
