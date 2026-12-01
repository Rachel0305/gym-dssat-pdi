"""Raw policy outcomes and unpaired Welch contrasts; cached-data plotting only."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/paper_weather_estimation_073_20261021/final_v2';OUT.mkdir(exist_ok=False)
files=['results/paper_weather_072_20261020/final_v2/policy_source_80.csv','results/paper_weather_072_20261020/final_v2/weather_contrasts_15.csv','prompts/2026-10-21_073_weather_estimation_plot.md']
p=pd.read_csv(ROOT/files[0]);d=pd.read_csv(ROOT/files[1]);sites=['SY','LC','YC','HL','FQ'];routes=['historical','augmented']
assert len(p)==80 and not p.duplicated(['site','regime','seed']).any()
assert p.groupby(['site','regime']).size().eq(8).all()
specs=[('grain_yield_kg_ha','yield','产量','Grain yield','kg/ha','kg ha$^{-1}$'),('total_irrigation_mm','irrigation','灌溉量','Irrigation','mm','mm'),('total_n_kg_ha','nitrogen','施氮量','Nitrogen input','kg N/ha','kg N ha$^{-1}$')]
for metric,*_ in specs:
    for site in sites:
        h=p.loc[p.site.eq(site)&p.regime.eq('historical'),metric];a=p.loc[p.site.eq(site)&p.regime.eq('augmented'),metric]
        vh=h.var(ddof=1)/len(h);va=a.var(ddof=1)/len(a);df=(vh+va)**2/(vh*vh/(len(h)-1)+va*va/(len(a)-1));se=np.sqrt(vh+va);delta=a.mean()-h.mean();half=t.ppf(.975,df)*se
        row=d[d.site.eq(site)&d.metric.eq(metric)].iloc[0]
        assert np.allclose([h.mean(),a.mean(),delta,delta-half,delta+half],[row.historical_mean,row.augmented_mean,row.delta_augmented_minus_historical,row.welch95_low,row.welch95_high],rtol=0,atol=1e-8)
p.to_csv(OUT/'policy_source_80.csv',index=False,encoding='utf-8-sig');d.to_csv(OUT/'contrasts_source_15.csv',index=False,encoding='utf-8-sig')
plt.rcParams.update({'font.size':7,'axes.labelsize':7,'axes.titlesize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'svg.fonttype':'none','pdf.fonttype':42})
colors=['#387CA3','#C17A40'];markers=['o','^'];pointrows=[];qa={}
for metric,slug,zhname,enname,zhunit,enunit in specs:
    dm=d[d.metric.eq(metric)];values=p[metric];rlo=float(values.min());rhi=float(values.max());rspan=max(rhi-rlo,1);rawlim=(rlo-.12*rspan,rhi+.16*rspan)
    dlo=min(0,float(dm.welch95_low.min()));dhi=max(0,float(dm.welch95_high.max()));dspan=dhi-dlo;difflim=(dlo-.16*dspan,dhi+.16*dspan)
    for lang in ['zh','en']:
        zh=lang=='zh';plt.rcParams['font.family']='Microsoft YaHei' if zh else 'Arial'
        fig=plt.figure(figsize=(183/25.4,132/25.4));gs=fig.add_gridspec(2,5,height_ratios=[1.35,1],left=.12,right=.98,bottom=.20,top=.80,hspace=.34,wspace=.22)
        for col,site in enumerate(sites):
            raw=fig.add_subplot(gs[0,col]);diffax=fig.add_subplot(gs[1,col]);row=dm[dm.site.eq(site)].iloc[0]
            for k,route in enumerate(routes):
                q=p[p.site.eq(site)&p.regime.eq(route)].sort_values([metric,'seed']);xs=k+np.linspace(-.16,.16,8)
                raw.scatter(xs,q[metric],s=16,marker=markers[k],color=colors[k],edgecolor='white',linewidth=.35,zorder=3)
                raw.plot([k-.24,k+.24],[q[metric].mean()]*2,color='#222222',lw=1.35,zorder=4)
                if lang=='en':
                    for x,(_,item) in zip(xs,q.iterrows()):pointrows.append(dict(metric=metric,site=site,regime=route,seed=int(item.seed),x=float(x),raw_value=float(item[metric]),group_mean=float(q[metric].mean())))
            raw.set_title(site,pad=8);raw.set_xlim(-.45,1.45);raw.set_ylim(*rawlim);raw.set_xticks([0,1],['未增强','增强'] if zh else ['Hist.','Aug.']);raw.tick_params(axis='both',labelsize=6.3,length=2.5)
            raw.yaxis.set_major_locator(MaxNLocator(nbins=4,prune='both'));raw.yaxis.grid(True,color='#ebebeb',lw=.45,zorder=0)
            v=row.delta_augmented_minus_historical
            diffax.errorbar(.5,v,yerr=[[v-row.welch95_low],[row.welch95_high-v]],fmt='D',color='#344D5C',markersize=4,capsize=3,elinewidth=1.15,zorder=3)
            diffax.axhline(0,color='#777777',ls=(0,(3,3)),lw=.75,zorder=1);diffax.set_ylim(*difflim);diffax.set_xlim(-.12,1.12);diffax.set_xticks([])
            diffax.yaxis.set_major_locator(MaxNLocator(nbins=4,prune='both'));diffax.yaxis.grid(True,color='#eeeeee',lw=.45,zorder=0);diffax.tick_params(labelsize=6.3,length=2.5)
            diffax.text(.5,-.12,f'Δ = {v:+.1f}',transform=diffax.transAxes,ha='center',va='top',fontsize=6.5)
            if col==0:
                raw.set_ylabel(('各模型十年均值' if zh else 'Policy ten-year mean')+'\n'+(zhunit if zh else enunit))
                diffax.set_ylabel(('增强 − 未增强' if zh else 'Aug. − Hist.')+'\n'+(zhunit if zh else enunit))
            else:
                raw.tick_params(labelleft=False);diffax.tick_params(labelleft=False)
        fig.suptitle((zhname+'：原始结果与均值差') if zh else (enname+': raw outcomes and mean contrasts'),y=.98,fontsize=10)
        handles=[Line2D([],[],marker=markers[k],color=colors[k],linestyle='None',markersize=4,label=label) for k,label in enumerate(['未增强训练','天气增强训练'] if zh else ['Historical-weather training','Augmented-weather training'])]
        handles.append(Line2D([],[],color='#222222',lw=1.35,label='组均值' if zh else 'Group mean'))
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.55,.935),ncol=3,frameon=False,fontsize=6.8,columnspacing=1.1,handletextpad=.4)
        fig.text(.55,.10,'上：每点为一个模型，短横线为组均值。下：均值差及Welch 95%区间。' if zh else 'Top: eight policies per route, with group means. Bottom: mean difference and Welch 95% interval.',ha='center',fontsize=6.4)
        fig.text(.55,.055,'验证年份2014—2023；无seed配对。区间跨零不等于无效或等效。' if zh else 'Evaluation: 2014–2023; unpaired runs. Crossing zero establishes neither no effect nor equivalence.',ha='center',fontsize=6.2)
        fig.text(.55,.022,'五站增强处理不同，按站点分别解释；非YC运行时合同仍待完整核实。' if zh else 'Site-specific augmentation procedures; runtime-contract verification remains incomplete outside YC.',ha='center',fontsize=6)
        name=slug+'_estimation_'+lang
        for ext in ['png','pdf','svg','tiff']:
            opts={'dpi':240} if ext=='png' else ({'dpi':600,'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {})
            fig.savefig(OUT/(name+'.'+ext),**opts)
        fig.canvas.draw();renderer=fig.canvas.get_renderer();outside=[]
        for text in fig.findobj(matplotlib.text.Text):
            if text.get_visible() and text.get_text():
                bb=text.get_window_extent(renderer)
                if bb.width>0 and bb.height>0 and (bb.x0<0 or bb.y0<0 or bb.x1>fig.bbox.width or bb.y1>fig.bbox.height):outside.append(text.get_text())
        assert not outside,outside
        qa[name]={'all_text_within_canvas':True,'raw_points':80,'mean_segments':10,'contrast_intervals':5}
        plt.close(fig)
pd.DataFrame(pointrows).to_csv(OUT/'raw_point_coordinates_240.csv',index=False,encoding='utf-8-sig');assert len(pointrows)==240
(OUT/'读图说明与图注.md').write_text('''# 天气对照估计图

## 怎么读

产量图作为正文候选；灌溉和施氮以相同结构分别展示。每列一个站点。

上层：蓝色圆点为未增强、橙色三角为增强，每组8个模型，各点是模型2014—2023十年均值。黑色短横线是组均值，不是中位数，也没有额外误差线。点的横向错位只显示重合，不是时间或seed顺序，更没有同编号seed配对。

下层：菱形是增强组均值减未增强组均值，竖线是Welch双侧95%区间；零虚线表示两组均值相同。原始值与差值使用不同量程，但同一层五站量程相同。这里没有专家基线。读者可先比较两组原始点与均值，再看差值估计的精度。

本图与072的数值完全一致，只新增原始结果层，不改变统计方法。全部15区间均跨零，不证明无效或等效。五站增强方法不同，逐站解释，不能合并因果效应。仍只支持“当前训练和历史验证窗口下未观察到一致收益”。不画密度曲线，以免n=8产生精确分布形状的错觉。

## 中文图注（产量；水氮图替换指标及单位）

**图X｜天气增强对照的原始产量与均值差。** 五列依次为SY、LC、YC、HL和FQ。上层展示每路线8个训练策略的2014—2023十年平均产量及组均值（短横线）；点仅横向错位以显示重合，纵向数值未变，无seed配对。下层菱形为增强减未增强的组均值差，竖线为独立两样本Welch双侧95%区间，零虚线表示两路线均值相同。各层五站共享纵轴量程，两层分别使用原始值和差值量程。年份不作为独立训练重复；区间为未作多重比较校正的逐项区间，仅反映固定历史年份与配置下训练重复的不确定性。增强流程跨站不同，非YC运行时合同仍待完整核实；不合并解释为单一增强因果效应，不以跨零推断无效或等效。

## English caption

**Fig. X | Raw policy yields and mean contrasts between training routes.** Columns show SY, LC, YC, HL and FQ. Top panels display ten-year mean yields over 2014–2023 for eight policies per route, with group means indicated by horizontal segments. Horizontal offsets reveal overlaps without altering outcomes or pairing equally numbered seeds. Bottom panels show augmented-minus-historical mean differences (diamonds) and unpaired two-sided Welch 95% intervals, with dashed lines at zero difference. Axis limits are shared across sites within each tier; raw-outcome and contrast tiers use separate scales. Years are not independent training replicates. Intervals are pointwise, unadjusted for multiplicity, and conditional on the fixed historical window and configurations. Augmentation procedures differ among sites and runtime-contract verification remains incomplete outside YC. Crossing zero establishes neither no effect nor equivalence.

原072图保持不变。SVG/PDF保留文字，600dpi TIFF及PNG预览同时保存。未新增训练、模拟或模型加载。期刊最终规范尚未指定。
''',encoding='utf-8')
qa.update(contrasts_verified=15,policies=80,raw_coordinates=240,no_training=True,no_simulation=True,visual_review='pending')
(OUT/'quality_checks.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf-8')
hashes={v:hashlib.sha256((ROOT/v).read_bytes()).hexdigest() for v in files};hashes['scripts/build_weather_estimation_073.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(OUT/'source_sha256.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
print(json.dumps(qa,ensure_ascii=False))
