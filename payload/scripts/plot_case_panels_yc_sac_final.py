from pathlib import Path
import pandas as pd

daily = Path("scripts/plot_seven_scenarios_2023.py")
code = daily.read_text(encoding="utf-8-sig")
code = code.replace("case_year_panels_seven_scenarios_2023", "case_year_panels_seven_scenarios_2023_yc_sac_final")
code = code.replace('keys=["site","method","seed","step"]', 'sac.loc[sac.site.eq("YC"), "step"] = 100000\nkeys=["site","method","seed","step"]')
code = code.replace('        part=pd.read_csv(path)', '''        if site == "YC" and r.method == "SAC":
            path=Path("results/sac_8seed_replay_20261119/replays/YC/SAC/100000_1/2023/daily.csv")
        part=pd.read_csv(path)''')
anchor = 'exec(compile(code,str(script),"exec"))'
assert code.count(anchor) == 1
code = code.replace(anchor, '''code = code.replace("for site, record in selected.iterrows():",
    "labels = {key: labels[key] for key in ('R3','PPO','A2C','SAC','official_extension_expert','recorded_farmer_template','dssat_auto_external_n')}\nfor site, record in selected.iterrows():")
exec(compile(code,str(script),"exec"))'''.replace(')}\nfor', ')}\\nfor'))
exec(compile(code, str(daily), "exec"))

annual = Path("scripts/plot_annual_case_checkpoints.py")
code = annual.read_text(encoding="utf-8-sig")
code = code.replace('keys=["site","method","year","seed","step"]', 'sac.loc[sac.site.eq("YC"), "step"] = 100000\nkeys=["site","method","year","seed","step"]')
code = code.replace('    d=pd.read_csv(p/folder)', '''    source = p/folder
    if r.site == "YC" and r.method == "SAC":
        source = Path("results/sac_8seed_replay_20261119/replays/YC/SAC/100000_1/seasons.csv")
    d=pd.read_csv(source)''')
code = code.replace("annual_site_panels_case_overlap", "annual_site_panels_case_overlap_yc_sac_final")
anchor = "exec(plot)"
assert code.count(anchor) == 1
code = code.replace(anchor, '''legend = ' fig.legend(*axes.flat[0].get_legend_handles_labels(),'
assert plot.count(legend) == 1
plot = plot.replace("zip(axes.flat,cols,labels)", "zip(list(axes.flat)[1:],cols,labels)")
plot = plot.replace("chr(97+ix)", "chr(98+ix)")
plot = plot.replace("ax=axes.flat[5]", "ax=axes.flat[0]")
plot = plot.replace('"(f)"', '"(a)"')
plot = plot.replace('ncol=5,frameon=False)', 'ncol=5,frameon=False,fontsize=13)')
plot = plot.replace('note,fontsize=9', 'note,fontsize=12')
plot = plot.replace(legend, """ handles, legend_labels = axes.flat[1].get_legend_handles_labels()
 by_label = dict(zip(legend_labels, handles))
 order = ["R3", "PPO", "A2C", "SAC", "Expert"]
 fig.legend([by_label[label] for label in order], order,""")
plot = plot.replace("fig.tight_layout(rect=(0,.07,1,.9))", "fig.subplots_adjust(left=.09,right=.96,bottom=.10,top=.88,wspace=.40,hspace=.20)")
exec(plot)''')
exec(compile(code, str(annual), "exec"))


