"""Plot saved seasonal outputs only; no simulation, no overwrite."""
import csv,json,hashlib,math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/lc_joint_five_scenario_20261105'
BASE=ROOT/'results/forecast_five_scenario_120_corrected_HL_20261027/all_five_sites_seed_year_scenario.csv'
PPO=ROOT/'results/weather_ppo_manual/joint_ppo_trial01/runs/LC/joint/seed0/formal/evaluation/yearly_results.csv'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
    OUT.mkdir(exist_ok=False)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':10})
    scenarios=['null','recorded_farmer_template','dssat_auto_external_n','official_extension_expert','joint_ppo']
    names=['不灌溉不施氮','农户模板','DSSAT自动管理（实际N=0）','专家方案','联合PPO seed0']
    colors=['#777777','#d98a25','#4477aa','#9564a6','#14866d']
    rows=[]
    for r in read(BASE):
        if r['site']!='LC' or r['scenario'] not in scenarios[:4] or int(float(r['seed']))!=0:continue
        y,i,n,et=map(float,[r['grain_yield_kg_ha'],r['actual_irrigation_mm'],r['actual_nitrogen_kg_ha'],r['etcp_mm']])
        rows.append(dict(year=int(r['year']),scenario=r['scenario'],Y=y,I=i,N=n,WP=y/(10*et) if et else '',PFP=y/n if n else ''))
    for r in read(PPO):rows.append(dict(year=int(r['year']),scenario='joint_ppo',Y=float(r['yield_kg_ha']),I=float(r['irrigation_mm']),N=float(r['nitrogen_kg_ha']),WP=float(r['WP_ET_kg_m3']),PFP=float(r['PFP_N'])))
    assert len(rows)==50 and len({(r['scenario'],r['year']) for r in rows})==50
    with (OUT/'yearly_five_scenario.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    metrics=[('Y','籽粒产量 (kg/ha)'),('I','灌溉量 (mm)'),('N','施氮量 (kg/ha)'),('WP','蒸散水分生产力 WP_ET (kg/m³)'),('PFP','氮肥偏生产力 PFP_N (kg/kg)')]
    def draw(ax,key,label):
        for s,name,color in zip(scenarios,names,colors):
            data=sorted([r for r in rows if r['scenario']==s],key=lambda r:r['year'])
            vals=[r[key] if r[key]!='' else math.nan for r in data]
            ax.plot([r['year'] for r in data],vals,label=name,color=color,marker='o',ms=4,lw=2 if s=='joint_ppo' else 1.4)
        ax.set_ylabel(label);ax.set_xticks(range(2014,2024));ax.tick_params(axis='x',rotation=45);ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
        if key=='PFP':ax.text(.02,.95,'N=0的情景不计算PFP_N',transform=ax.transAxes,va='top',fontsize=9,color='#555555')
    fig,axs=plt.subplots(3,2,figsize=(14,12));axs=axs.ravel()
    for ax,(key,label) in zip(axs,metrics):draw(ax,key,label)
    axs[5].axis('off');handles,labels=axs[0].get_legend_handles_labels();axs[5].legend(handles,labels,loc='upper left',frameon=False,fontsize=12)
    axs[5].text(0,.47,'评价年份：2014–2023\n联合PPO：100080步，seed0\n四组对照：复用既有修订结果\n新旧输入合同尚待统一核验\n本图为探索性对照，未新增模拟',transform=axs[5].transAxes,va='top',linespacing=1.8)
    fig.suptitle('LC：天气增强＋理想7天天气预报 PPO 五情景逐年对照',fontsize=17)
    fig.tight_layout(rect=(0,0,1,.96))
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'LC_joint_five_scenario_yearly.{ext}',dpi=180)
    plt.close(fig)
    for key,label in metrics:
        fig,ax=plt.subplots(figsize=(11,5));draw(ax,key,label);ax.legend(loc='upper center',bbox_to_anchor=(.5,1.22),ncol=3,frameon=False,fontsize=9);fig.tight_layout();fig.savefig(OUT/f'yearly_{key}.png',dpi=180);plt.close(fig)
    (OUT/'audit.json').write_text(json.dumps(dict(rows=50,years=10,scenarios=5,zero_N_PFP='undefined',sources=[dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in [BASE,PPO]],limitation='Existing conventional controls reused; joint input contract matching pending; no causal attribution to weather features',simulation_runs=0),indent=2),encoding='utf-8')
    print(OUT)
if __name__=='__main__':main()
