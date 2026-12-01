from pathlib import Path
import hashlib,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/section32_annual_layout_20261101'
OUT.mkdir(exist_ok=True)
source=ROOT/'results/section32_figures_20261031_attempt03/plotting_data_annual.csv'
data=pd.read_csv(source)
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':10,'axes.titlesize':12,'axes.labelsize':11,'xtick.labelsize':9,'ytick.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'pdf.fonttype':42,'svg.fonttype':'none'})
fig=plt.figure(figsize=(180/25.4,140/25.4))
# Six equal columns allow bottom panels to shift half a panel width to the centre.
gs=fig.add_gridspec(2,6,left=.125,right=.985,bottom=.13,top=.94,wspace=1.15,hspace=.42)
slots=[(0,slice(0,2)),(0,slice(2,4)),(0,slice(4,6)),(1,slice(1,3)),(1,slice(3,5))]
for i,(site,slot) in enumerate(zip(['SY','HL','LC','YC','FQ'],slots)):
 ax=fig.add_subplot(gs[slot]);q=data[data.site.eq(site)]
 ax.axhline(0,color='#777777',ls=':',lw=.8,zorder=0)
 ax.plot(q.year,q.difference,'o-',color='#246B8E',lw=1.6,ms=4.5)
 ax.set(xlim=(2013.55,2023.45),ylim=(-1650,500),xticks=[2014,2017,2020,2023],yticks=[-1500,-1000,-500,0,500])
 ax.set_title(f'{chr(65+i)}  {site}',loc='left',fontweight='bold',pad=7)
 ax.tick_params(axis='x',rotation=0,pad=4)
 # Keep identical ticks; show numeric y labels on the first panel of each row.
 if i not in (0,3):ax.tick_params(labelleft=False)
fig.supxlabel('Year',y=.025,fontsize=11)
fig.supylabel('Yield difference (A − H) (kg ha$^{-1}$)',x=.012,fontsize=11)
for ext in ['png','pdf','svg']:fig.savefig(OUT/f'figure_section32_annual.{ext}',dpi=400)
plt.close(fig)
caption='''**Figure Sx. Annual maize grain-yield differences between weather-augmented and historical-weather PPO management across five sites during 2014–2023.** Panels A–E represent SY, HL, LC, YC and FQ, respectively. Each point is the augmented-group mean yield minus the historical-group mean yield (A − H) for the indicated evaluation year, with eight trained policies in each group. Positive values indicate higher yield in the augmented group; negative values indicate lower yield. Lines connect annual estimates without smoothing. All five panels have identical dimensions and the same vertical range (−1650 to 500 kg ha⁻¹); dotted horizontal lines mark zero difference. The same blue line and circular markers are used throughout. The lower two panels are centred beneath the upper three. Years are repeated evaluations of the same policies, rather than independent training replicates. No year-specific significance tests or significance symbols are included. These descriptive differences concern the fixed 2014–2023 evaluation period and do not establish performance in arbitrary future years.

**中文图名：天气增强与历史天气训练的PPO水氮管理策略在五个站点2014—2023年间的逐年玉米籽粒产量差异。** A—E分别对应SY、HL、LC、YC和FQ。每个点为对应年份增强组8个策略的平均产量减去历史组8个策略的平均产量（A−H）；正值表示增强组产量较高，负值表示较低。连线仅连接年度估计值，未作平滑。五个子图大小一致，纵轴统一为−1650至500 kg ha⁻¹，水平虚线表示零差异；各站点均使用蓝色线条和圆点。下排两个子图整体居中。不同年份是同一组策略的重复评价，不能视作独立训练重复。本图不进行逐年显著性检验，也不添加显著性符号；结论限于固定评价期。
'''
(OUT/'figure_caption.md').write_text(caption,encoding='utf-8')
(OUT/'layout_record.json').write_text(json.dumps({'width_mm':180,'height_mm':140,'layout':'3 top + 2 centred bottom; equal panel sizes','ylim':[-1650,500],'source':str(source.relative_to(ROOT)),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'statistical_recalculation':False},indent=2),encoding='utf-8')
print(OUT)
