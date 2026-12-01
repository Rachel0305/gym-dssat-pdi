from pathlib import Path
import sys
R=Path(__file__).resolve().parents[1];D=R/'results/all_models_best_checkpoint_three_sets_20261129';REV=D/'revision_fq2018_layout_stability'
mode=sys.argv[1] if len(sys.argv)>1 else 'baseline';assert mode in ['baseline','low_sd']
B=REV/mode;B.mkdir(parents=True,exist_ok=True)
s=(R/'scripts/build_four_stage_best_figures_20261129.py').read_text(encoding='utf-8-sig')
s=s.replace("B=R/'results/all_models_best_checkpoint_three_sets_20261129';q=pd.read_csv(B/'four_stage_candidates.csv',keep_default_na=False)","DATA_B=R/'results/all_models_best_checkpoint_three_sets_20261129';B=DATA_B/'revision_fq2018_layout_stability'/MODE;q=pd.read_csv(DATA_B/'four_stage_candidates.csv',keep_default_na=False)")
s=s.replace("  if r.site=='FQ' and year==2018:continue\n",'')
s=s.replace("p=B/'replays'/r.policy_id/str(year)","p=DATA_B/'replays'/r.policy_id/str(year)")
s=s.replace("B/'replays'/r.policy_id/'2023/daily.csv'","DATA_B/'replays'/r.policy_id/'2023/daily.csv'")
anchor="ex=ref.groupby('site')"
insert="""fqref=pd.read_csv(root/'annual_site_panels_case_overlap_yc_sac_final/annual_case_policy_metrics.csv')
fqref=fqref[(fqref.site=='FQ')&(fqref.method=='Expert')&(fqref.year==2018)].copy();assert len(fqref)==1
fqref['regime']='';fqref['seed']=0;fqref['score']=.158*fqref.yield_kg_ha-1.1*fqref.irrigation_mm-.79*fqref.nitrogen_kg_ha
ref=pd.concat([ref,fqref],ignore_index=True);assert len(ref)==50
"""
s=s.replace(anchor,insert+anchor)
if mode=='low_sd':
 a=s.index('for r in q.itertuples():');b=s.index("a['PFP_N']=a.PFP_N_kg_kg",a)
 s=s[:a]+"a=pd.read_csv(DATA_B/'revision_fq2018_layout_stability/baseline/all_candidate_annual_metrics.csv');a['regime']=a.regime.fillna('');"+s[b:]
 s=s.replace("top=best[best['rank']<=8].copy();representatives=top[top['rank']==1].copy();assert len(top)==160 and len(representatives)==20", "top=pd.read_csv(DATA_B/'revision_fq2018_layout_stability/low_sd_selected_top8.csv',keep_default_na=False);representatives=top[top['rank']==1].copy();assert len(top)==160 and len(representatives)==20")
# Existing Expert event source uses the original corrected 2018 reference stream.
s=s.replace("old_events.method.eq('Expert')&~(old_events.site.eq('FQ')&old_events.year.eq(2018))","old_events.method.eq('Expert')")
s=s.replace("FQ 2018 omitted for all policies; crosses indicate zero N.","FQ 2018 uses archived corrected weather; crosses indicate zero N.")
climate_anchor="climate=pd.read_csv(root/'annual_site_panels_multiseed_expert_gray/all_sites_annual_climate.csv');cols="
s=s.replace(climate_anchor,"""climate=pd.read_csv(root/'annual_site_panels_multiseed_expert_gray/all_sites_annual_climate.csv')
import sys
sys.path.insert(0,str(R/'five_site_masked_r3_forecast'))
from forecast_rain import read_wth_rows
cm=json.loads((R/'benchmark_results/088_00_fq2018_input_quality_correction/088_00_correction_manifest.json').read_text())
wr=read_wth_rows([R/cm['corrected_weather']]);vals=[v for day,v in wr.items() if day.year==2018]
mask=(climate.site=='FQ')&(climate.year==2018)
climate.loc[mask,'annual_rainfall_mm']=sum(v['rain'] for v in vals)
climate.loc[mask,'annual_mean_temperature_c']=np.mean([(v['tmax']+v['tmin'])/2 for v in vals])
climate.to_csv(out/'climate_inputs.csv',index=False)
cols=""")
# Patch the executed seven-panel template only; do not modify the original script.
anchor="code=code.replace('fig.savefig(path,dpi=150)'"
pos=s.index(anchor)
layout_patch="""code=code.replace('    rain=data.groupby','    data["date"]=pd.to_datetime(data["date"],format="mixed",errors="raise")\\n    rain=data.groupby')
code=code.replace('fig,axes=plt.subplots(7,1,figsize=(11,11.8),sharex=True,sharey=True)','fig,axes=plt.subplots(7,1,figsize=(11,9.2),sharex=True,sharey=True)')
code=code.replace('ax.set_title(f"({chr(97+i)}) {name}",loc="left",fontsize=9)','ax.text(.012,.94,f"({chr(97+i)}) {name}",transform=ax.transAxes,va="top",ha="left",fontsize=10,bbox=dict(facecolor="white",edgecolor="none",alpha=.8,pad=1.2))')
code=code.replace('nf=ax.twinx()','nf=ax.twinx()\\n        nf.spines["right"].set_visible(True)\\n        nf.spines["right"].set_linewidth(.8)')
code=code.replace('stress=ax.twinx()','stress=ax.twinx()\\n        stress.spines["right"].set_visible(True)\\n        stress.spines["right"].set_linewidth(.8)')
code=code.replace('fig.autofmt_xdate()','import matplotlib.dates as mdates\\n    ticks=pd.date_range(data.date.min().normalize(),data.date.max().normalize(),freq="10D")\\n    axes[-1].set_xticks(ticks)\\n    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))\\n    plt.setp(axes[-1].get_xticklabels(),rotation=35,ha="right")')
code=code.replace('fig.tight_layout(rect=(0,0,1,.95))','fig.subplots_adjust(left=.08,right=.83,bottom=.07,top=.95,hspace=.14)')
"""
s=s[:pos]+layout_patch+s[pos:]
if mode=='low_sd':
 s=s.replace('Best four-stage representative policy','Low-SD subset representative policy')
 s=s.replace("code=code.replace('fig.savefig(path,dpi=150)'", "code=code.replace('fig.suptitle(f\"{site} · {year}\",y=.995)','fig.suptitle(f\"{site} · {year} | Low-SD subset\",y=.995)')\ncode=code.replace('fig.savefig(path,dpi=150)'")
exec(compile(s,'revised_builder','exec'),dict(__file__=str(R/'scripts/build_four_stage_best_figures_20261129.py'),__name__='__main__',MODE=mode))
