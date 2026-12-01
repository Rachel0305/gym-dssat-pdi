"""Add policy-level interannual SD contrast to Section 3.3, preserving prior estimates."""
from pathlib import Path
import json,random,shutil
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'results/section33_figures_20261101'
OUT=ROOT/'results/section33_three_panel_20261101';i=1
while OUT.exists():
 i+=1;OUT=ROOT/f'results/section33_three_panel_20261101_attempt{i:02d}'
OUT.mkdir()
S=['SY','HL','LC','YC','FQ'];rng=random.Random(20261031)
a=pd.read_csv(ROOT/'results/three_route_results_126_20261027/annual_1200.csv')
tbl=pd.read_csv(BASE/'table_section33_summary.csv')
sub=a[a.regime.isin(['historical','forecast'])].copy()
assert not sub.duplicated(['site','regime','seed','year']).any()
assert sub.groupby(['site','regime','seed']).year.apply(lambda x:sorted(x)==list(range(2014,2024))).all()
sd=sub.groupby(['site','regime','seed']).grain_yield_kg_ha.std(ddof=1).reset_index(name='interannual_sd')
assert len(sd)==80
sd.to_csv(OUT/'per_seed_interannual_sd.csv',index=False)
rows=[]
for site in S:
 h=sd[(sd.site==site)&(sd.regime=='historical')].interannual_sd.to_numpy()
 f=sd[(sd.site==site)&(sd.regime=='forecast')].interannual_sd.to_numpy()
 assert len(h)==len(f)==8
 delta=f.mean()-h.mean()
 draws=sorted(np.mean(rng.choices(f.tolist(),k=8))-np.mean(rng.choices(h.tolist(),k=8)) for _ in range(10000))
 vh=h.var(ddof=1)/8;vf=f.var(ddof=1)/8;se=np.sqrt(vh+vf);df=(vh+vf)**2/(vh**2/7+vf**2/7);margin=student_t.ppf(.975,df)*se
 rows.append(dict(site=site,metric='Interannual yield SD',unit='kg ha-1',H_mean=h.mean(),F_mean=f.mean(),difference=delta,percent_change=100*delta/h.mean(),low=draws[250],high=draws[9749],welch_low=delta-margin,welch_high=delta+margin,n_H=8,n_F=8))
r=pd.DataFrame(rows).set_index('site').loc[S]
combined=pd.concat([tbl,pd.DataFrame(rows)],ignore_index=True);combined.to_csv(OUT/'table_section33_summary.csv',index=False)
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':14,'axes.titlesize':16,'axes.labelsize':14,'xtick.labelsize':13,'ytick.labelsize':13,'legend.fontsize':12,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'pdf.fonttype':42,'svg.fonttype':'none'})
blue='#246B8E';orange='#B35D22';y=np.arange(5)
fig=plt.figure(figsize=(10.8,8.6));gs=fig.add_gridspec(2,2,height_ratios=[1.1,1],left=.14,right=.96,bottom=.105,top=.94,wspace=.36,hspace=.56)
ax=fig.add_subplot(gs[0,0]);bx=fig.add_subplot(gs[0,1]);q=tbl[tbl.metric=='Yield'].set_index('site').loc[S]
ax.axvline(0,color='#777777',ls=':',lw=.8)
ax.errorbar(q.difference,y,xerr=np.vstack([q.difference-q.low,q.high-q.difference]),fmt='o',color=blue,ms=7,capsize=4,lw=1.8)
ax.set(yticks=y,yticklabels=S,ylim=(4.6,-.6),xlabel='Yield difference (kg ha$^{-1}$)',title='Mean yield');ax.text(-.19,1.08,'A',transform=ax.transAxes,fontweight='bold',fontsize=17)
bx.axvline(0,color='#777777',ls=':',lw=.8)
for j,site in enumerate(S):
 z=r.loc[site];bx.plot([z.welch_low,z.welch_high],[j+.10]*2,color=orange,ls='--',lw=2);bx.plot([z.low,z.high],[j-.10]*2,color=blue,lw=2);bx.plot(z.difference,j,'o',color='#283640',ms=7)
bx.set(yticks=y,yticklabels=S,ylim=(4.6,-.6),xlabel='Interannual yield SD difference (kg ha$^{-1}$)',title='Interannual yield variability');bx.text(-.19,1.08,'B',transform=bx.transAxes,fontweight='bold',fontsize=17)
bx.legend(handles=[Line2D([0],[0],color=blue,label='Bootstrap 95% CI'),Line2D([0],[0],color=orange,ls='--',label='Welch 95% CI')],loc='upper center',bbox_to_anchor=(.45,-.25),ncol=2,frameon=False,handlelength=2,columnspacing=1.2)
cx=fig.add_subplot(gs[1,:]);v=tbl.pivot(index='site',columns='metric',values='percent_change').reindex(index=S,columns=['Irrigation','N application','PFP_N','WP_ET']).to_numpy()
im=cx.imshow(v,cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-60,vcenter=0,vmax=60),aspect='auto',interpolation='nearest')
cx.set(yticks=y,yticklabels=S,xticks=range(4),xticklabels=['Irrigation','N application','PFP$_N$','WP$_{ET}$']);cx.tick_params(length=0);cx.set_title('Resource inputs and productivity',pad=10);cx.text(-.09,1.10,'C',transform=cx.transAxes,fontweight='bold',fontsize=17)
for j in range(5):
 for k in range(4):cx.text(k,j,f'{v[j,k]:+.1f}%',ha='center',va='center',fontsize=13,color='white' if abs(v[j,k])>39 else '#202020')
cb=fig.colorbar(im,ax=cx,fraction=.025,pad=.025);cb.ax.set_title('% change',fontsize=12,pad=10);cb.ax.tick_params(labelsize=11)
fig.text(.115,.015,'All contrasts: F − H. Colours indicate direction, not management benefit.',fontsize=11,color='#555555')
for ext in ['png','pdf','svg']:fig.savefig(OUT/f'figure_section33_main.{ext}',dpi=400)
plt.close(fig)
cap=(BASE/'figure_captions.md').read_text(encoding='utf-8')
cap=cap.replace('Panel B shows 100', 'Panel B shows the difference in group means of policy-specific ten-year yield sample SDs (ddof=1). Solid blue intervals use independent policy bootstrap (10,000 replicates, Python random.Random(20261031), discrete sorted indices 250 and 9749); dashed orange intervals use the Welch–Satterthwaite method. Vertical offsets separate interval methods; both concern the same point estimate. This measures interannual variability within policies, not variability between training seeds. Lower SD alone does not establish better management. Panel C shows 100')
cap=cap.replace('B为相对H组均值', 'B为两组策略年际产量样本标准差的均值之差：先对每个策略十年产量计算样本标准差（ddof=1），再比较各8个策略标准差的组均值。蓝实线为独立策略Bootstrap区间，橙虚线为Welch区间，二者上下错开仅为便于阅读；圆点为共同差值估计。该指标反映策略跨年份波动，较低波动不能单独认定管理改善。新增标准差Bootstrap沿用3.2的10000次Python random.Random(20261031)与离散分位索引250/9749；其他指标保留此前3.3数值。C为相对H组均值')
cap=cap.replace('yield, irrigation, nitrogen application and resource productivity','yield, interannual yield variability, irrigation, nitrogen application and resource productivity')
(OUT/'figure_captions.md').write_text(cap,encoding='utf-8')
md=['# 3.3补充年际产量波动与三Panel主图','', 'A均产、B年际SD、C水氮投入与生产率；布局、字体、点线样式参照3.2 attempt03。','所有差值F−H。A/C沿用前版3.3数值；新增B采用每策略十年样本SD，再比较两组8个SD均值。','不重算年度显著性；区间未作多重比较校正，仅反映固定十年条件下训练seed不确定性。理想预报及合同可比性限制继续保留。','', '|站点|SD差值 kg/ha|Bootstrap 95% CI|Welch 95% CI|','|---|---:|---|---|']
for site,z in r.iterrows():md.append(f'|{site}|{z.difference:+.1f}|[{z.low:.1f}, {z.high:.1f}]|[{z.welch_low:.1f}, {z.welch_high:.1f}]|')
(OUT/'report_zh.md').write_text('\n'.join(md),encoding='utf-8')
# Updated table includes all thirty endpoint rows and both SD intervals.
lines=['# Table Sx','', '|Site|Metric|H|F|F−H|Change %|Bootstrap 95%|Welch 95%|n H/F|','|---|---|---:|---:|---:|---:|---|---|---|']
for _,z in combined.iterrows():
 w=f'[{z.welch_low:.3f}, {z.welch_high:.3f}]' if pd.notna(z.get('welch_low')) else 'NA'
 lines.append(f'|{z.site}|{z.metric}|{z.H_mean:.3f}|{z.F_mean:.3f}|{z.difference:+.3f}|{z.percent_change:+.2f}|[{z.low:.3f}, {z.high:.3f}]|{w}|{z.n_H}/{z.n_F}|')
(OUT/'table_section33_summary.md').write_text('\n'.join(lines),encoding='utf-8')
shutil.copy2(__file__,OUT/Path(__file__).name)
print(OUT)
print(r[['difference','low','high','welch_low','welch_high']].round(2).to_string())
