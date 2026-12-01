"""Compute unpaired route-mean contrasts from existing policy summaries only."""
from pathlib import Path
import hashlib,json
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/paper_weather_072_20261020/final_v2';OUT.mkdir(exist_ok=False)
inputs=['results/benefit_reliability_066_20261019/primary_policy_table_80.csv','results/benefit_reliability_066_20261019/weather_yield_Welch_vs_bootstrap.csv','results/advisor_evidence_065_20261018_attempt02/weather_route_effects_seed_bootstrap.csv','prompts/2026-10-20_072_weather_route_contrasts.md']
p=pd.read_csv(ROOT/inputs[0]);old_ci=pd.read_csv(ROOT/inputs[1]);old_delta=pd.read_csv(ROOT/inputs[2])
sites=['SY','LC','YC','HL','FQ'];metrics=['grain_yield_kg_ha','total_irrigation_mm','total_n_kg_ha']
assert len(p)==80 and not p.duplicated(['site','regime','seed']).any()
assert p.groupby(['site','regime']).size().eq(8).all()
assert np.isfinite(p[metrics]).all().all()
rows=[]
for site in sites:
    for metric in metrics:
        h=p.loc[p.site.eq(site)&p.regime.eq('historical'),metric];a=p.loc[p.site.eq(site)&p.regime.eq('augmented'),metric]
        vh=float(h.var(ddof=1)/len(h));va=float(a.var(ddof=1)/len(a));se=float(np.sqrt(vh+va));assert se>0
        df=(vh+va)**2/(vh**2/(len(h)-1)+va**2/(len(a)-1));diff=float(a.mean()-h.mean());half=float(t.ppf(.975,df)*se)
        row=dict(site=site,metric=metric,historical_n=len(h),augmented_n=len(a),historical_mean=float(h.mean()),augmented_mean=float(a.mean()),historical_sd=float(h.std(ddof=1)),augmented_sd=float(a.std(ddof=1)),delta_augmented_minus_historical=diff,standard_error=se,welch_df=df,welch95_low=diff-half,welch95_high=diff+half,interval_includes_zero=bool(diff-half<=0<=diff+half))
        prev=old_delta[old_delta.site.eq(site)&old_delta.metric.eq(metric)].iloc[0];assert np.isclose(diff,prev.delta,rtol=0,atol=1e-8)
        if metric=='grain_yield_kg_ha':
            prev=old_ci[old_ci.site.eq(site)].iloc[0]
            assert np.allclose([diff,df,diff-half,diff+half],[prev.difference,prev.welch_df,prev.welch_low,prev.welch_high],rtol=0,atol=1e-8)
        assert row['welch95_low']<=diff<=row['welch95_high']
        rows.append(row)
d=pd.DataFrame(rows);assert len(d)==15
d.to_csv(OUT/'weather_contrasts_15.csv',index=False,encoding='utf-8-sig')
p[['site','regime','seed']+metrics].to_csv(OUT/'policy_source_80.csv',index=False,encoding='utf-8-sig')
wide=d.pivot(index='site',columns='metric',values='delta_augmented_minus_historical').reindex(sites)
wide.to_csv(OUT/'mean_differences_5_sites.csv',encoding='utf-8-sig')
plt.rcParams.update({'font.size':7,'axes.labelsize':7.5,'axes.titlesize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.linewidth':.6,'svg.fonttype':'none','pdf.fonttype':42})
qa={}
for lang in ['zh','en']:
    zh=lang=='zh';plt.rcParams['font.family']='Microsoft YaHei' if zh else 'Arial'
    fig,axs=plt.subplots(1,3,figsize=(183/25.4,103/25.4),sharey=True)
    fig.subplots_adjust(left=.08,right=.975,top=.79,bottom=.235,wspace=.28)
    titles=['产量差','灌溉差','施氮差'] if zh else ['Yield difference','Irrigation difference','Nitrogen-input difference']
    units=['kg/ha','mm','kg N/ha'] if zh else ['kg ha$^{-1}$','mm','kg N ha$^{-1}$']
    for k,metric in enumerate(metrics):
        ax=axs[k];q=d[d.metric.eq(metric)].set_index('site').loc[sites]
        lo=min(0,float(q.welch95_low.min()));hi=max(0,float(q.welch95_high.max()));span=hi-lo
        ax.set_xlim(lo-.13*span,hi+.13*span);ax.set_ylim(-.55,4.65)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4,prune='both'))
        for j,site in enumerate(sites):
            row=q.loc[site];y=4-j;v=row.delta_augmented_minus_historical
            ax.errorbar(v,y,xerr=[[v-row.welch95_low],[row.welch95_high-v]],fmt='o',color='#355D78',markersize=4,capsize=2.5,elinewidth=1,zorder=3)
            ax.annotate(f'{v:+.1f}',(v,y),xytext=(0,8),textcoords='offset points',ha='center',va='bottom',fontsize=7,color='#243E50')
        ax.set_yticks(range(5),sites[::-1]);ax.tick_params(axis='y',length=0,pad=5);ax.tick_params(axis='x',length=3,width=.6,labelsize=6.5)
        ax.axvline(0,color='#777777',ls=(0,(3,3)),lw=.7,zorder=1);ax.yaxis.grid(True,color='#eeeeee',lw=.5,zorder=0)
        ax.set_title(titles[k],pad=10);ax.set_xlabel(units[k],labelpad=6)
        ax.text(-.13,1.16,chr(97+k),transform=ax.transAxes,fontsize=10,fontweight='bold')
    fig.suptitle('天气增强路线 − 未增强路线' if zh else 'Augmented-weather minus historical-weather training',y=.965,fontsize=10)
    fig.text(.53,.115,'点：均值差；横线：Welch 95%区间；零线：两路线均值相同。' if zh else 'Points: mean differences; lines: Welch 95% intervals; zero: equal route means.',ha='center',fontsize=6.8)
    fig.text(.53,.065,'每路线8次训练，每策略按2014—2023十年均值评价；五站增强处理不同。' if zh else 'Eight runs per route; each policy averaged over 2014–2023. Augmentation differs among sites.',ha='center',fontsize=6.5)
    fig.text(.53,.025,'区间为逐项区间，未作多重比较校正；跨零不代表无效或等效。' if zh else 'Pointwise intervals, without multiplicity adjustment; crossing zero does not establish no effect or equivalence.',ha='center',fontsize=6.2)
    name='weather_contrasts_'+lang
    for ext in ['png','pdf','svg','tiff']:
        kw={'dpi':240} if ext=='png' else ({'dpi':600,'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {})
        fig.savefig(OUT/(name+'.'+ext),**kw)
    fig.canvas.draw();ren=fig.canvas.get_renderer();outside=[]
    for txt in fig.findobj(matplotlib.text.Text):
        if txt.get_visible() and txt.get_text():
            bb=txt.get_window_extent(ren)
            if bb.width>0 and bb.height>0 and (bb.x0<0 or bb.y0<0 or bb.x1>fig.bbox.width or bb.y1>fig.bbox.height):outside.append(txt.get_text())
    assert not outside,outside
    qa[lang]={'all_text_within_canvas':True,'svg_text_elements':len(ET.parse(OUT/(name+'.svg')).findall('.//{http://www.w3.org/2000/svg}text'))}
    plt.close(fig)
lines=['# 结论四：天气增强逐站对照','','## 一、数字结果','','全部差值为增强路线减未增强路线；本图不使用专家或模板作零点。每组8个训练策略，各策略为2014—2023十年均值。','','|站点|指标|未增强均值|增强均值|增强减未增强|Welch 95%区间|','|---|---|---|---|---|---|']
names=dict(zip(metrics,['产量 kg/ha','灌溉 mm','施氮 kg N/ha']))
for r in d.itertuples():lines.append(f'|{r.site}|{names[r.metric]}|{r.historical_mean:.1f}|{r.augmented_mean:.1f}|{r.delta_augmented_minus_historical:+.1f}|[{r.welch95_low:.1f}, {r.welch95_high:.1f}]|')
lines+=['','## 二、数据分析与结论','','1. **产量方向不一致。** SY、LC、YC、HL的差值分别约−482、−329、−247、−324 kg/ha，FQ约+61 kg/ha。五站产量区间均包含零，当前样本不能确定差异方向，不能声称显著减产、无效或等效。','','2. **投入变化也不一致。** SY和HL的灌溉与施氮点估计均降低；LC、YC灌溉降低而施氮增加；FQ两投入点估计均增加。减少投入同时伴随产量变化，不能仅据投入方向称为综合改善。各项区间见表，点估计不是已确认的正负效应。','','3. **主结论：在当前各站训练路线、固定100K检查点及历史验证窗口下，未观察到天气增强带来一致的产量与资源投入收益。** 这检验了当前路线是否改善表现，不证明天气增强一般无效，也没有证明其提高未来极端天气适应性。收益重复比例见结论二，不在本图重复计算。','','## 三、中文图注','','**图X｜天气增强与未增强训练路线的逐站产量及资源投入对照。** a–c分别表示产量、灌溉量和施氮量差值，计算为增强路线减未增强路线。点为各路线8个策略均值之差；横线为独立两样本Welch双侧95%区间；零虚线表示两组均值相同。同编号seed不作配对。每个策略按2014—2023十年验证均值评价，年份不视为独立训练重复。三个指标均采用相同区间方法；15个区间为逐项区间，未作多重比较校正，未进行整体显著性或等效推断。区间只描述固定验证年份和当前模型设置下训练重复的不确定性，不覆盖未来年份或DSSAT结构误差。五站增强生成方式不同，非YC运行时合同尚未完整核实，因此为逐站路线对照，不合并为单一增强处理的因果效应。产量正差表示增产，投入正差表示用量增加；左右方向不统一代表优劣。','','## 四、English caption','','**Fig. X | Site-specific contrasts between weather-augmented and historical-weather training routes.** a–c show differences in grain yield, irrigation and nitrogen input, respectively, computed as augmented minus historical-weather training. Points are differences between means of eight trained policies per route; horizontal bars are unpaired, two-sided Welch 95% intervals. Each policy is evaluated by its ten-year mean over 2014–2023; years are not treated as independent training replicates, and equally numbered seeds are not paired. The dashed vertical line denotes zero difference. All 15 intervals are pointwise and unadjusted for multiplicity; no simultaneous, equivalence or general no-effect conclusion is drawn. They describe training-run uncertainty conditional on the fixed historical evaluation window, without accounting for future-weather or simulator structural uncertainty. Augmentation procedures differ among sites, and runtime-contract checks remain incomplete outside YC; these are conditional within-site route comparisons rather than a pooled causal augmentation effect. Positive input differences indicate greater resource use, not necessarily improved management.','','## 五、审计与执行','','80个策略唯一、10组各8、15个均值差均与065一致；5站产量Welch自由度和上下限均与066一致。水氮区间本次从策略级数据重算。完整15行表保留均值、标准差、标准误和Welch自由度，不混用bootstrap区间。无新增训练、模拟、模型加载；图为183×103mm候选版，期刊最终格式尚未指定。']
(OUT/'结论四_数字表分析与图注.md').write_text('\n'.join(lines),encoding='utf-8')
qa.update(n_policies=80,n_per_route=8,n_contrasts=15,differences_match_065=True,yield_intervals_match_066=True,intervals_including_zero=d.groupby('metric').interval_includes_zero.sum().to_dict(),no_training=True,no_simulation=True,no_model_loading=True,visual_review='pending')
(OUT/'quality_checks.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf-8')
hashes={v:hashlib.sha256((ROOT/v).read_bytes()).hexdigest() for v in inputs};hashes['scripts/build_weather_contrasts_072.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(OUT/'source_sha256.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
print(json.dumps(qa,ensure_ascii=False));print(d[['site','metric','delta_augmented_minus_historical','welch95_low','welch95_high']].round(3).to_string(index=False))
