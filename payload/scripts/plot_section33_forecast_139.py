"""Section 3.3: descriptive perfect-forecast versus historical route comparison."""
from pathlib import Path
import hashlib,json,shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/section33_figures_20261101';k=1
while OUT.exists():
 k+=1;OUT=ROOT/f'results/section33_figures_20261101_attempt{k:02d}'
OUT.mkdir()
S=['SY','HL','LC','YC','FQ'];rng=np.random.default_rng(20261101)
paths=['results/three_route_results_126_20261027/policy_120.csv','results/three_route_results_126_20261027/annual_1200.csv']
p=pd.read_csv(ROOT/paths[0]);a=pd.read_csv(ROOT/paths[1])
assert not p.duplicated(['site','regime','seed']).any()
assert not a.duplicated(['site','regime','seed','year']).any()
assert len(p)==120 and len(a)==1200
metrics=['grain_yield_kg_ha','total_irrigation_mm','total_n_kg_ha','PFP_N','WP_ET_kg_m3']
names=['Yield','Irrigation','N application','PFP_N','WP_ET'];units=['kg ha-1','mm','kg N ha-1','kg grain kg-1 N','kg m-3']
rows=[];missing=[]
for site in S:
 for regime in ['historical','forecast']:
  sub=p[(p.site==site)&(p.regime==regime)]
  assert len(sub)==8 and sub.seed.nunique()==8
  for _,r in sub.iterrows():
   z=a[(a.site==site)&(a.regime==regime)&(a.seed==r.seed)]
   assert len(z)==10 and set(z.year)==set(range(2014,2024))
   for metric in metrics:
    x=z[metric].mean()
    assert np.isclose(x,r[metric],equal_nan=True,atol=1e-8),(site,regime,r.seed,metric)
    if pd.isna(r[metric]):missing.append(dict(site=site,regime=regime,seed=r.seed,metric=metric))
 for metric,name,unit in zip(metrics,names,units):
  h=p[(p.site==site)&(p.regime=='historical')][metric].dropna().to_numpy()
  f=p[(p.site==site)&(p.regime=='forecast')][metric].dropna().to_numpy()
  assert np.isfinite(h).all() and np.isfinite(f).all()
  d=f.mean()-h.mean()
  draws=f[rng.integers(len(f),size=(10000,len(f)))].mean(1)-h[rng.integers(len(h),size=(10000,len(h)))].mean(1)
  lo,hi=np.quantile(draws,[.025,.975],method='linear')
  rows.append(dict(site=site,metric=name,unit=unit,H_mean=h.mean(),F_mean=f.mean(),difference=d,percent_change=100*d/h.mean(),low=lo,high=hi,n_H=len(h),n_F=len(f)))
t=pd.DataFrame(rows);t.to_csv(OUT/'table_section33_summary.csv',index=False)
p[p.regime.isin(['historical','forecast'])].to_csv(OUT/'plotting_data_seed80.csv',index=False)
pd.DataFrame(missing).to_csv(OUT/'undefined_policy_metrics.csv',index=False)
y=[]
for site in S:
 for year in range(2014,2024):
  sub=a[(a.site==site)&(a.year==year)]
  y.append(dict(site=site,year=year,difference=sub[sub.regime=='forecast'].grain_yield_kg_ha.mean()-sub[sub.regime=='historical'].grain_yield_kg_ha.mean()))
y=pd.DataFrame(y);y.to_csv(OUT/'plotting_data_annual.csv',index=False)
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':10,'axes.titlesize':12,'axes.labelsize':11,'xtick.labelsize':9,'ytick.labelsize':10,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'pdf.fonttype':42,'svg.fonttype':'none'})
blue='#246B8E'
def save(fig,name):
 for ext in ['png','pdf','svg']:fig.savefig(OUT/f'{name}.{ext}',dpi=400)
 plt.close(fig)
fig=plt.figure(figsize=(180/25.4,160/25.4));gs=fig.add_gridspec(2,1,left=.16,right=.93,bottom=.11,top=.94,height_ratios=[1,1.05],hspace=.48)
ax=fig.add_subplot(gs[0]);q=t[t.metric=='Yield'].set_index('site').loc[S];yy=np.arange(5)
ax.axvline(0,color='#777777',ls=':',lw=.8)
ax.errorbar(q.difference,yy,xerr=np.vstack([q.difference-q.low,q.high-q.difference]),fmt='o',color=blue,ms=5,capsize=3,lw=1.6)
ax.set(yticks=yy,yticklabels=S,ylim=(4.6,-.6),xlabel='Yield difference (F − H) (kg ha$^{-1}$)')
ax.set_title('A  Mean yield',loc='left',fontweight='bold')
bx=fig.add_subplot(gs[1]);v=t.pivot(index='site',columns='metric',values='percent_change').reindex(index=S,columns=names[1:]).to_numpy()
bound=max(45,int(np.ceil(np.abs(v).max()/5)*5))
im=bx.imshow(v,cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-bound,vcenter=0,vmax=bound),aspect='auto',interpolation='nearest')
bx.set(yticks=yy,yticklabels=S,xticks=range(4),xticklabels=['Irrigation','N application','PFP$_N$','WP$_{ET}$'])
bx.tick_params(length=0);bx.set_title('B  Resource inputs and productivity',loc='left',fontweight='bold',pad=10)
for j in range(5):
 for k in range(4):bx.text(k,j,f'{v[j,k]:+.1f}%',ha='center',va='center',fontsize=10,color='white' if abs(v[j,k])>bound*.65 else '#202020')
cb=fig.colorbar(im,ax=bx,fraction=.035,pad=.04);cb.ax.set_title('%',fontsize=10,pad=8)
fig.text(.16,.025,'F − H; colour indicates direction and magnitude of change.',fontsize=8,color='#555555')
save(fig,'figure_section33_main')
fig=plt.figure(figsize=(180/25.4,140/25.4));gs=fig.add_gridspec(2,6,left=.125,right=.985,bottom=.13,top=.94,wspace=1.15,hspace=.42)
slots=[(0,slice(0,2)),(0,slice(2,4)),(0,slice(4,6)),(1,slice(1,3)),(1,slice(3,5))]
lo=min(-1650,np.floor(y.difference.min()/250)*250);hi=max(500,np.ceil(y.difference.max()/250)*250)
for i,(site,slot) in enumerate(zip(S,slots)):
 ax=fig.add_subplot(gs[slot]);q=y[y.site==site];ax.axhline(0,color='#777777',ls=':',lw=.8)
 ax.plot(q.year,q.difference,'o-',color=blue,lw=1.6,ms=4.5)
 ax.set(xlim=(2013.55,2023.45),ylim=(lo,hi),xticks=[2014,2017,2020,2023]);ax.set_title(f'{chr(65+i)}  {site}',loc='left',fontweight='bold',pad=7)
 if i not in (0,3):ax.tick_params(labelleft=False)
fig.supxlabel('Year',y=.025,fontsize=11);fig.supylabel('Yield difference (F − H) (kg ha$^{-1}$)',x=.012,fontsize=11)
save(fig,'figure_section33_annual')
md=['# Table Sx：理想预报组与历史训练组的水氮管理表现','', '|站点|指标|单位|H均值|F均值|F−H|变化%|探索性95% CI|有效n H/F|','|---|---|---|---:|---:|---:|---:|---|---|']
for _,r in t.iterrows():md.append(f'|{r.site}|{r.metric}|{r.unit}|{r.H_mean:.3f}|{r.F_mean:.3f}|{r.difference:+.3f}|{r.percent_change:+.2f}|[{r.low:.3f}, {r.high:.3f}]|{r.n_H}/{r.n_F}|')
(OUT/'table_section33_summary.md').write_text('\n'.join(md),encoding='utf-8')
caption='''# 3.3图名与图注

**Figure X. Differences in maize yield, irrigation, nitrogen application and resource productivity between perfect-weather-forecast and historical-weather PPO management across five Chinese agricultural sites, 2014–2023.** H denotes the historical-training route and F the archived perfect-weather-forecast route. All differences are F minus H. Panel A shows the difference in group-average ten-year mean grain yield; points are estimates and horizontal bars are exploratory 95% percentile bootstrap confidence intervals. Each policy is first averaged over the same ten evaluation years. Policies, rather than years, are independently resampled within each route (10,000 replicates, NumPy default_rng seed 20261101; linearly interpolated 2.5th and 97.5th percentiles). Same-numbered seeds are not assumed to be paired. Panel B shows 100×(F−H)/H calculated from route means for irrigation, nitrogen application, partial factor productivity of applied nitrogen (PFP_N) and evapotranspiration-based water productivity (WP_ET). The RdBu_r colour scale is centred on zero and symmetric: blue means negative, red positive and white near zero. Equal absolute changes have the same colour intensity. Colours encode numerical changes, not management benefit. PFP_N and WP_ET are means of annual policy-level ratios, rather than ratios of group means. Zero-N ratios remain undefined and are excluded; valid policy counts are reported in Table Sx. Other endpoints include eight policies per route. Intervals are unadjusted for multiple comparisons and conditional on the fixed years and archived weather schedules. Input-contract equivalence is not fully certified, so these are descriptive route contrasts rather than isolated causal forecast effects. There is no augmented-plus-forecast fourth group. Ideal information does not represent operational forecast accuracy.

**图X：五个中国农业站点2014—2023年理想天气预报与历史天气训练PPO策略的产量、水氮投入及资源生产率差异。** H为历史训练路线，F为归档的理想天气预报路线，差值均为F−H。A中点表示两组十年平均产量之差，横线为按训练策略独立重采样得到的探索性95%区间；零线左侧表示预报组产量较低，右侧表示较高。B为相对H组均值的百分比变化，蓝色表示减少、红色表示增加、白色表示接近零；颜色深浅仅反映变化幅度，不评价农业收益。PFP_N表示单位施氮量对应的籽粒产量，WP_ET表示单位蒸散耗水量对应的籽粒产量；两者保留年度比值先在策略内平均、再在组内平均的口径。零施氮时PFP_N未定义，不补零；详表列出有效策略数。每组共8个训练seed，评价期固定为2014—2023年，区间未作多重比较校正。由于运行合同尚未全部认证，结果是条件明确的路线比较，不能直接归因于预报信息本身。

**Figure Sx. Annual maize grain-yield differences between perfect-weather-forecast and historical-weather PPO management across SY, HL, LC, YC and FQ during 2014–2023.** Panels A–E correspond to the five sites in that order. Points show differences between annual group means of eight policies per route (F−H). Lines connect observations without smoothing. All panels have identical dimensions and the same vertical scale; dotted lines indicate zero. The bottom two panels are centred. Years are repeated evaluations of policies, not independent training replicates. No annual significance tests or significance symbols are used. Positive values mean higher yield in F and negative values lower yield. The input-contract and perfect-forecast limitations in Figure X also apply.

**图Sx：SY、HL、LC、YC和FQ五站点2014—2023年理想预报与历史训练PPO策略的逐年籽粒产量差异。** A—E依次对应上述五站。每个点为对应年份F组8个策略平均产量减H组8个策略平均产量；正值为F组较高，负值为较低。连线连接年度差值，未作平滑。五图大小和纵轴范围完全相同，水平虚线表示零差异，下排两图整体居中。年份属于同一组策略的重复评价，不视作独立训练重复，不进行逐年显著性检验。

**Table Sx. Site-specific management outcomes for historical and perfect-weather-forecast PPO routes.** H and F report means of policy-level ten-year averages; differences and percentages use F−H and 100×(F−H)/H. Bootstrap intervals concern absolute differences. Units and valid policy counts are supplied for every endpoint. Undefined PFP_N values are excluded rather than replaced with zero. WP_ET uses grain yield/(10×ETCP) in kg m−3. The exploratory intervals reflect training-seed variability under fixed evaluation conditions.
'''
(OUT/'figure_captions.md').write_text(caption,encoding='utf-8')
notes=['# Results 3.3图表记录','', '状态：FIGURES_READY_WITH_CAVEATS。','主比较：forecast minus historical。126及079已明确无增强+预报第四组；纠正此前把预报减增强称增量收益的建议。','数据检查：80个H/F策略均有完整十年；唯一键、策略均值与年度汇总逐项核对通过。','本轮以独立策略为抽样单位重新计算10000次percentile bootstrap，numpy随机种子20261101；不同于076的预报减增强比较，也不同于079的4000次随机流，区间轻微差异不代表旧结果错误。旧数据和统计文件保留。','PFP_N采用有效策略均值，有效数及未定义条目见表与CSV。','3.2风格：蓝色点线、零线、180mm宽、年度三上两下居中；主图热图RdBu_r零中心对称色标。','图表仅支持归档路线描述，合同可比性未全部闭合；不宣称预报因果效果、实务预报价值或不同预报质量效果。','未训练、未模拟、未新增天气数据或逐年显著性检验。','', '## 五站产量对比']
for _,r in t[t.metric=='Yield'].iterrows():notes.append(f'- {r.site}: F−H={r.difference:+.1f} kg/ha；95% CI [{r.low:.1f}, {r.high:.1f}]。')
notes+=['','## 图表的使用','正文使用figure_section33_main与完整汇总表；年度图作为补充，全部seed十年均值另存CSV便于核对。','尚不能写“新增预报在增强基础上的收益”。只有理想预报一路，不能构造预报质量梯度图。']
(OUT/'report_zh.md').write_text('\n'.join(notes),encoding='utf-8')
(ROOT/'docs/2026-11-01_section33_figures.md').write_text('\n'.join(notes)+'\n\n'+caption,encoding='utf-8')
(OUT/'source_sha256.json').write_text(json.dumps({p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},indent=2),encoding='utf-8')
shutil.copy2(__file__,OUT/Path(__file__).name)
print(json.dumps({'output':str(OUT),'color_limit':bound,'missing':missing,'annual_ylim':[lo,hi]},ensure_ascii=True))
