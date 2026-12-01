"""Two-panel descriptive seed distribution and candidate counts; Python only."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'results/section34_evidence_20261102';OUT=BASE/'simplified_v1';OUT.mkdir(exist_ok=False)
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
sources=[BASE/'all_120_verified_policies.csv',BASE/'candidate_screening_v1/counts_15_groups.csv']
p=read(sources[0]);counts=read(sources[1]);S=['SY','HL','LC','YC','FQ'];R=['historical','augmented','forecast'];C=['#246B8E','#B48140','#7C689A'];N=['Historical','Augmented','Perfect forecast']
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':8,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':8,'ytick.labelsize':7,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'svg.fonttype':'none','pdf.fonttype':42,'legend.frameon':False})
fig=plt.figure(figsize=(9.8,6.7));gs=fig.add_gridspec(2,1,height_ratios=[1.2,1],left=.085,right=.98,top=.86,bottom=.12,hspace=.55)
top=gs[0].subgridspec(1,5,wspace=.13)
for i,s in enumerate(S):
    ax=fig.add_subplot(top[i]);ax.axhline(0,color='.55',lw=.7);ax.axhline(-5,color='.6',ls=':',lw=.8)
    for j,r in enumerate(R):
        rr=sorted([x for x in p if x['site']==s and x['regime']==r],key=lambda x:int(x['seed']))
        yy=np.array([float(x['yield_delta_pct']) for x in rr]);assert len(yy)==8
        ax.scatter(j+np.linspace(-.16,.16,8),yy,s=23,color=C[j],edgecolors='white',linewidths=.4,zorder=3)
        ax.plot([j-.23,j+.23],[yy.mean()]*2,color=C[j],lw=1.7)
    ax.set(xlim=(-.5,2.5),ylim=(-62,15),xticks=[0,1,2],xticklabels=['H','A','F'],title=s,yticks=[-60,-40,-20,0,10])
    if i==0:ax.set_ylabel('Ten-year mean yield vs reference (%)')
    else:ax.tick_params(labelleft=False)
    if i==0:ax.text(-.4,1.17,'A',transform=ax.transAxes,fontweight='bold',fontsize=12)
fig.legend(handles=[Line2D([],[],marker='o',ls='',color=c,label=n,markersize=5) for c,n in zip(C,N)],loc='upper center',bbox_to_anchor=(.54,.98),ncol=3,fontsize=9)
fig.text(.085,.915,'All 8 seeds per site and route; short lines show group means',fontsize=9)
bottom=gs[1].subgridspec(1,3,wspace=.22)
titles=['Yield below 95% of reference','Yield-gain candidates','Yield-retention / saving candidates']
keys=['below','yield_gain','saving_operation_candidate']
for col,(title,k) in enumerate(zip(titles,keys)):
    ax=fig.add_subplot(bottom[col])
    for j,r in enumerate(R):
        vals=[]
        for s in S:
            row=next(x for x in counts if x['site']==s and x['route']==r)
            vals.append(8-int(row['yield_floor']) if k=='below' else int(row[k]))
        xx=np.arange(5)+(j-1)*.24
        bars=ax.bar(xx,vals,width=.22,color=C[j],zorder=3)
        for bar,v in zip(bars,vals):
            if v:ax.text(bar.get_x()+bar.get_width()/2,v+.12,str(v),ha='center',va='bottom',fontsize=7,color=C[j])
    ax.set(xticks=range(5),xticklabels=S,ylim=(0,8.8),yticks=[0,2,4,6,8],title=title)
    ax.yaxis.grid(True,color='#ececec',lw=.6);ax.set_axisbelow(True)
    if col==0:ax.set_ylabel('Number of seeds (out of 8)');ax.text(-.19,1.18,'B',transform=ax.transAxes,fontweight='bold',fontsize=12)
    else:ax.tick_params(labelleft=False)
fig.text(.085,.06,'Gain: yield ≥101% of reference. Retention / saving: yield ≥95%, neither input increased,',fontsize=8)
fig.text(.085,.033,'at least one input reduced ≥10%, and operation screen passed. Categories are exploratory.',fontsize=8)
for ext in ['png','svg','pdf']:fig.savefig(OUT/f'figure34_simplified.{ext}',dpi=300,facecolor='white')
plt.close(fig)
(OUT/'figure_contract_and_caption_zh.md').write_text('''# 简化3.4主图：全部seed表现与候选数量

核心结论：不同路线的策略表现分化具有站点依赖性，天气扩展没有一致增加候选数量。
结构：quantitative grid；Python/matplotlib；9.8×6.7英寸组会预览，PNG 300dpi，SVG可编辑文字及PDF TrueType。尚非最终期刊缩放版。

A：五站各自分面、使用相同纵轴完整展示全部120策略，未裁去任何低产seed。每站H/A/F各8个策略，点为2014–2023十年平均产量相对冻结参照变化，横向偏移只为分辨点；短线为均值，虚线为−5%的探索性底线，不是显著性界限。SY/HL/YC/FQ参照为Expert，LC为Farmer template。H/A/F为历史/增强/理想预报路线，跨路线seed不配对。

B：每站每路线8个seed中，低于95%产量底线、增产候选、保产节资候选的数量。增产要求平均产量≥101%参照，不限制投入；保产节资要求平均产量≥95%、水氮均不增加、至少一项减少10%，并满足小灌≤15mm占比≤2/3、频率≤Expert 1.5倍。固定日程不否决候选。零高柱表示数量0；标签显示非零数量。

三类统计不是互斥分组，不堆叠、不加总成失败数。本批两类候选无重叠，低产策略不能进入任一候选。既有事后探索性筛选，非部署成功率或非劣效检验，无显著性检验。沿用126共同FQ2018质量控制版本，路线合同未全部认证，描述性比较不代表孤立天气效应。未新增训练或模拟。
''',encoding='utf-8')
(OUT/'source_sha256.json').write_text(json.dumps({str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in [*sources,Path(__file__)]},indent=2),encoding='utf-8')
print(OUT)
