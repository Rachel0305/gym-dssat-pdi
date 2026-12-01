from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

root = Path("results/five_site_selected_policy_comparison")
out = root / "sac_case_selection"
out.mkdir(exist_ok=True)
short = pd.read_csv(root / "shortlist_sac_screen.csv").query("method == 'SAC'")
old_cases = pd.read_csv(root / "representative_year_policy_features.csv")
names = dict(null="Null", recorded_farmer_template="Recorded template",
             dssat_auto_external_n="DSSAT auto + external N", official_extension_expert="Official expert")
measure = {"i": ("irrigation_executed_mm", 15), "n": ("nitrogen_executed_kg_ha", 40)}
cols = ["date", "rainfall_mm", "irrigation_executed_mm", "nitrogen_executed_kg_ha",
        "water_stress_index_wspd", "nitrogen_stress_index_nstd", "soil_water_mm", "policy"]


def features(rows):
    res = {}
    rows = rows.copy()
    rows["date"] = pd.to_datetime(rows.date, format="mixed")
    dap = (rows.date-rows.date.min()).dt.days+1
    signature = []
    for prefix, (field, threshold) in measure.items():
        actions = pd.to_numeric(rows[field])
        active = actions.gt(0)
        count = int(active.sum())
        small = int((active & actions.le(threshold+.01)).sum())
        res.update({prefix+"_count":count, prefix+"_total":actions.sum(),
                    prefix+"_first":int(dap[active].min()) if count else 0,
                    prefix+"_early":actions[dap.le(10)].sum()/actions.sum() if count else 0,
                    prefix+"_small_fraction":small/count if count else 0,
                    prefix+"_frequent":small>=4 and small>count/2})
        signature.append(tuple(zip(dap[active],actions[active].round(2))))
    return res, tuple(signature)


cases, scores = [], []
for site, group in short.groupby("site"):
    previous = old_cases[old_cases.site.eq(site)]
    year = int(previous.year.iloc[0])
    old = pd.read_csv(root/f"{site}_{year}_daily.csv", keep_default_na=False)
    peers = [features(g)[0] for p,g in old.groupby("policy") if p in ("PPO","A2C","R3","DQN")]
    candidates = []
    for record in group.itertuples():
        dest = root/"replays"/site/"SAC"/f"{record.step}_{record.seed}"
        season = pd.read_csv(dest/"seasons.csv")
        assert season.year.nunique()==10
        streams = {int(y):features(pd.read_csv(dest/str(y)/"daily.csv")) for y in season.year}
        snapshots = [f[1] for f in streams.values()]
        late = sum(f[0]["i_frequent"] or f[0]["n_frequent"] for f in streams.values())
        avg = season[["yield_kg_ha","irrigation_mm","nitrogen_kg_ha"]].mean()
        case = season[season.year.eq(year)].iloc[0]
        opt = dict(site=site, year=year, seed=record.seed, step=record.step,
                   source=str(dest/str(year)/"daily.csv"), model=record.model,
                   case_yield=case.yield_kg_ha, ten_year_yield=avg.yield_kg_ha,
                   ten_year_irrigation=avg.irrigation_mm, ten_year_nitrogen=avg.nitrogen_kg_ha,
                   zero_input_years=int((season.irrigation_mm.eq(0)&season.nitrogen_kg_ha.eq(0)).sum()),
                   unique_schedules=len(set(snapshots)), frequent_small_years=late,
                   **streams[year][0])
        candidates.append(opt)
    table = pd.DataFrame(candidates)
    dims = [f"{p}_{k}" for p in measure for k in ["count","total","first","early"]]
    v = pd.concat([table[dims],pd.DataFrame(peers)[dims]],ignore_index=True)
    span=(v.max()-v.min()).replace(0,float("nan"))
    table["distinctiveness"] = [
        min(((row[dims].astype(float)-pd.Series(peer)[dims]).abs()/span).mean() for peer in peers)
        for _,row in table.iterrows()
    ]
    table["distinctiveness"] = table.distinctiveness.fillna(0)
    table["outcome_balance"] = (.5*table.case_yield.rank(pct=True)
                               +.25*table.i_total.rank(pct=True,ascending=False)
                               +.25*table.n_total.rank(pct=True,ascending=False))
    table["yield_floor"] = table.case_yield.ge(.75*table.case_yield.max()) & table.ten_year_yield.ge(.75*table.ten_year_yield.max())
    table["qualified"] = (table.yield_floor & table.unique_schedules.gt(1)
                          & table.frequent_small_years.le(2) & table.zero_input_years.lt(5)
                          & ~table.i_frequent & ~table.n_frequent & (table.i_total+table.n_total).gt(0))
    table["combined"] = .7*table.outcome_balance+.3*table.distinctiveness.rank(pct=True)
    table = table.sort_values(["qualified","yield_floor","combined","ten_year_yield","step","seed"],
                              ascending=[False,False,False,False,True,True])
    scores.append(table)
    winner = table.iloc[0]
    cases.append(winner)
    sac = pd.read_csv(winner.source).assign(policy="SAC")[cols]
    old = old.assign(policy=old.policy.astype(str))
    daily = pd.concat([old[old.policy.ne("SAC")][cols],sac],ignore_index=True)
    daily.date = pd.to_datetime(daily.date,format="mixed")
    for field in cols[1:-1]:
        daily[field] = pd.to_numeric(daily[field],errors="raise")
    rain = daily.groupby("date").rainfall_mm
    assert (rain.max()-rain.min()).le(.11).all()
    rain = rain.first()
    daily.to_csv(out/f"{site}_{year}_daily.csv",index=False)
    policies = [p for p in ["PPO","DQN","SAC","A2C","R3",*names] if p in set(daily.policy)]
    max_n = max(1,daily.nitrogen_executed_kg_ha.max())
    fig,axes=plt.subplots(len(policies),1,figsize=(11,1.55*len(policies)),sharex=True,sharey=True)
    for i,(policy,ax) in enumerate(zip(policies,axes)):
        g=daily[daily.policy.eq(policy)]
        bar=ax.bar(rain.index,rain,color="#c4dce9")
        q=g[g.irrigation_executed_mm.gt(0)]
        water=ax.vlines(q.date,0,q.irrigation_executed_mm,color="#b43d31",lw=1.7)
        n_axis=ax.twinx()
        q=g[g.nitrogen_executed_kg_ha.gt(0)]
        fert=n_axis.vlines(q.date,0,q.nitrogen_executed_kg_ha,color="#50722d",lw=1.7)
        n_axis.set(ylim=(0,max_n*1.1),ylabel="N (kg/ha)")
        stress=ax.twinx()
        stress.spines.right.set_position(("outward",45))
        w,=stress.plot(g.date,g.water_stress_index_wspd,color="#15668b",lw=1.2)
        n,=stress.plot(g.date,g.nitrogen_stress_index_nstd,color="#80548e",ls="--",lw=1.2)
        stress.set(ylim=(-.025,1.025),yticks=[0,.5,1],ylabel="Stress")
        label=names.get(policy,policy)
        if policy=="SAC":
            label+=f" · seed {winner.seed}, {winner.step:,} steps"
            if not winner.qualified:
                label+=" · criteria unmet"
        ax.set_title(f"({chr(97+i)}) {label}",loc="left",fontsize=9)
        ax.set_ylabel("Water (mm)")
    fig.suptitle(f"{site} · {year}",y=.995)
    fig.legend([bar,water,fert,w,n],["Rainfall","Irrigation","N applied","Water stress","N stress"],
               loc="upper center",bbox_to_anchor=(.5,.978),ncol=5,frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout(rect=(0,0,1,.955))
    path=out/f"{site}_{year}_SAC_selected_panel.png"
    fig.savefig(path,dpi=150)
    plt.close(fig)
    with Image.open(path) as im:
        im.verify()

assert len(cases)==5
pd.concat(scores).to_csv(out/"sac_candidates.csv",index=False)
selected=pd.DataFrame(cases)
selected.to_csv(out/"sac_selected.csv",index=False)
print(selected[["site","year","seed","step","qualified","case_yield","i_total","n_total","i_first","n_first"]].to_string(index=False))
