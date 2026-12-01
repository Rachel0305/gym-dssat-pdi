from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];B=R/'results/all_models_best_checkpoint_three_sets_20261129';out=B/'revision_fq2018_layout_stability/compact_preview';out.mkdir(exist_ok=True)
code=(R/'scripts/plot_current_case_year_panels.py').read_text(encoding='utf-8-sig').split('annual=root/')[0]
code=code.replace('source=root/"sac_case_selection"','source=DATA_SOURCE').replace('out=root/"case_year_panels_no_dqn_null"','out=OUTPUT').replace('selected=pd.read_csv(source/"sac_selected.csv").set_index("site")',"selected=pd.DataFrame({'site':['YC','LC','FQ','SY','HL'],'year':[2023]*5}).set_index('site')").replace('"SAC":"SAC"','"DQN":"DQN"')
code=code.replace('    rain=data.groupby', '    data["date"]=pd.to_datetime(data["date"],format="mixed",errors="raise")\n    rain=data.groupby')
code=code.replace('figsize=(11,11.8)','figsize=(11,9.2)').replace('nf=ax.twinx()','nf=ax.twinx()\n        nf.spines["right"].set_visible(True)').replace('stress=ax.twinx()','stress=ax.twinx()\n        stress.spines["right"].set_visible(True)')
code=code.replace('ax.set_title(f"({chr(97+i)}) {name}",loc="left",fontsize=9)','ax.text(.012,.94,f"({chr(97+i)}) {name}",transform=ax.transAxes,va="top",fontsize=10,bbox=dict(facecolor="white",edgecolor="none",alpha=.8,pad=1.2))')
code=code.replace('fig.autofmt_xdate()','import matplotlib.dates as mdates\n    axes[-1].set_xticks(pd.date_range(data.date.min().normalize(),data.date.max().normalize(),freq="10D"))\n    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))\n    plt.setp(axes[-1].get_xticklabels(),rotation=35,ha="right")')
code=code.replace('fig.tight_layout(rect=(0,0,1,.95))','fig.subplots_adjust(left=.08,right=.83,bottom=.07,top=.95,hspace=.14)').replace('fig.savefig(path,dpi=150)','fig.savefig(path,dpi=150)\n    fig.savefig(path.with_suffix(".pdf"))')
exec(compile(code,'compact_preview','exec'),dict(__file__=__file__,DATA_SOURCE=B/'case_year_panels_2023',OUTPUT=out))
