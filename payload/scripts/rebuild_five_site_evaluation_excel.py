from pathlib import Path
import runpy

import pandas as pd

source = Path("scripts/export_five_site_evaluation_excel.py")
code = source.read_text(encoding="utf-8-sig")
code = code.replace("five_site_all_seeds_daily_evaluation.xlsx",
                    "five_site_all_seeds_daily_evaluation_updated.xlsx")
insertion = """
metric_headers = ["站点","算法或基线","种子","年份","产量_kg_ha","灌溉_mm","施氮_kg_ha",
                  "ETCP_mm","WP_ET_kg_m3","PFP_N_kg_kg","来源","ETCP来源"]
metric_name = "统一季节指标"
sheet(metric_name, metric_headers).set_column(10,11,66)
verified_et = {}
for file in [Path("results/literature_ppo_sac_five_scenario/all_seasons_with_efficiency.csv"),
             Path("experiments/five_site_masked_a2c_8seed/five_scenario/all_seasons_with_efficiency.csv")]:
    for row in read(file):
        et = number(row,"ETCP_mm")
        if row["scenario"] == "rl_candidate" and et is not None and et > 0:
            verified_et[(row["site"].removesuffix("A"),row["method"],int(row["seed"]),int(row["year"]))] = (et,str(file))

def metric(key,y,i,n,et,src,et_src):
    assert all(x is not None and x >= 0 for x in [y,i,n]), (key,y,i,n)
    return [*key,y,i,n,et if et else "待核验 ETCP",
            y/(10*et) if et else "待核验 ETCP",
            y/n if n>0 else "不适用（零施氮）",str(src),et_src or "待核验"]

for key, src, row in evaluations:
    et, et_src = verified_et.get(key,(None,None))
    put(metric_name,metric(key,number(row,"final_grnwt"),number(row,"total_irrigation"),
                            number(row,"total_n"),et,src,et_src))
for site in sites:
    src=reference/site/"seed_00/tables"/f"{site}_five_scenario_season_summary.csv"
    for row in read(src):
        policy=row["scenario"]
        if policy!="rl_candidate":
            key=(site,policy,"固定基线",int(row["year"]))
            put(metric_name,metric(key,number(row,"grain_yield_kg_ha"),
                number(row,"actual_irrigation_mm"),number(row,"actual_nitrogen_kg_ha"),
                number(row,"etcp_mm"),src,str(src)))
assert sheets[metric_name][1]-1 == len(evaluations)+200
"""
assert code.count("raw_keys=set()") == 1
exec(compile(code.replace("raw_keys=set()", insertion+"\nraw_keys=set()"),str(source),"exec"))

