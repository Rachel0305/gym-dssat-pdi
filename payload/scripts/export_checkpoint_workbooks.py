import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import xlsxwriter
from openpyxl import load_workbook

out = Path("results/five_site_evaluation_archive/checkpoint_workbooks")
out.mkdir(exist_ok=True)
runs = {
    "PPO": "experiments/five_site_literature_maskableppo/runs",
    "SAC": "experiments/five_site_literature_sac/runs",
    "A2C": "experiments/five_site_masked_a2c_8seed/runs",
    "R3": "experiments/five_site_masked_r3/runs/r3",
    "DQN": "experiments/yc_literature_dqn/runs",
}
reference = Path("results/joint_ppo_daily_five_scenario_seed0-3_20261106")
archive = out.parent / "five_site_all_seeds_daily_evaluation_updated.xlsx"

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)

def value(v):
    if v is None or v == "":
        return None
    try:
        n = float(v)
        return n if math.isfinite(n) else None
    except ValueError:
        return v

def tail_step(path):
    with path.open("rb") as stream:
        end = stream.seek(0, 2)
        if not end:
            return None
        stream.seek(max(0, end-65536))
        last = stream.read().splitlines()[-1]
        return int(json.loads(last)["step"])

saved = defaultdict(set)
evaluated = defaultdict(dict)
for algorithm, folder in runs.items():
    for run in sorted(Path(folder).glob("*/*")):
        if not run.is_dir() or not run.name.isdecimal():
            continue
        site, seed = run.parent.name, int(run.name)
        for model in sorted(run.glob("*/checkpoint.zip")):
            actions = model.with_name("actions.jsonl")
            if actions.exists():
                step = tail_step(actions)
                if step:
                    saved[step].add((site,algorithm,seed,str(model)))
        files = sorted(run.glob("*/validation.csv"))
        replay = run / "checkpoint_replay.csv"
        if replay.exists():
            files.append(replay)
        for source in files:
            for row in read(source):
                if row["run_status"]!="ok":
                    continue
                step,year=int(row["checkpoint_step"]),int(row["year"])
                key=(site,algorithm,seed,year)
                old=evaluated[step].get(key)
                if old and any(abs(float(old[1][c])-float(row[c]))>.11
                               for c in ("final_grnwt","total_irrigation","total_n")):
                    raise ValueError((key,step,old[0],source))
                if old and Path(old[1]["daily_csv_path"]).is_file() and not Path(row["daily_csv_path"]).is_file():
                    continue
                evaluated[step][key]=(source,row)

et = {}
book=load_workbook(archive,read_only=True)
for row in list(book["统一季节指标"].values)[1:]:
    if isinstance(row[7],(float,int)):
        et[tuple(row[:4])]=row[7]
book.close()
final_steps={"PPO":100080,"A2C":100080,"R3":100080,"SAC":100000,"DQN":100000}
baseline_seasons={}
for site in {key[0] for rows in evaluated.values() for key in rows}:
    p=reference/site/"seed_00/tables"/f"{site}_five_scenario_season_summary.csv"
    baseline_seasons[site]=[row for row in read(p) if row["scenario"]!="rl_candidate"]
manifest=[]
for step in sorted(saved.keys() | evaluated.keys()):
    records=evaluated[step]
    path=out/f"checkpoint_{step:06d}.xlsx"
    workbook=xlsxwriter.Workbook(path,{"constant_memory":True,"tmpdir":str(out.resolve()),
                                      "strings_to_urls":False,"strings_to_formulas":False})
    header=workbook.add_format({"bold":True,"bg_color":"#214B61","font_color":"white"})
    tables={}
    def add(name,columns):
        ws=workbook.add_worksheet(name)
        ws.write_row(0,0,columns,header)
        ws.freeze_panes(1,0)
        ws.set_column(0,len(columns)-1,17)
        tables[name]=[ws,1,len(columns)]
    def put(name,row):
        ws,idx,width=tables[name]
        assert len(row)==width
        ws.write_row(idx,0,row)
        tables[name][1]+=1
    add("覆盖",["站点","算法","种子","训练步","可用评估年份","模型路径"])
    models=defaultdict(set)
    for site,algo,seed,model in sorted(saved[step]):
        models[(site,algo,seed)].add(model)
    for key,(_,row) in records.items():
        if row.get("model_path"):
            models[key[:3]].add(row["model_path"])
    for key,paths in sorted(models.items()):
        years=sorted(k[3] for k in records if k[:3]==key)
        put("覆盖",[*key,step,", ".join(map(str,years)) or "未保存评估"," | ".join(sorted(paths))])
    add("季节指标",["站点","算法或基线","种子","年份","训练步","产量_kg_ha","灌溉_mm","施氮_kg_ha",
                  "ETCP_mm","WP_ET_kg_m3","PFP_N_kg_kg","来源"])
    def season(key,y,i,n,t,src):
        return [*key,step,y,i,n,t or "待核验 ETCP",y/(10*t) if t else "待核验 ETCP",
                y/n if n else "不适用（零施氮）",str(src)]
    daily_paths={}
    raw_headers=set()
    for key,(src,row) in sorted(records.items()):
        y,i,n=(float(row[c]) for c in ("final_grnwt","total_irrigation","total_n"))
        t=et.get(key) if step==final_steps[key[1]] else None
        put("季节指标",season(key,y,i,n,t,src))
        p=Path(row["daily_csv_path"])
        if p.is_file():
            daily_paths[key]=p
            with p.open(encoding="utf-8-sig",newline="") as stream:
                raw_headers.update(next(csv.reader(stream)))
    selected_years=defaultdict(set)
    for site,_,_,year in records:
        selected_years[site].add(year)
    for site,years in selected_years.items():
        src=reference/site/"seed_00/tables"/f"{site}_five_scenario_season_summary.csv"
        for row in baseline_seasons[site]:
            year=int(row["year"])
            if year in years:
                put("季节指标",season((site,row["scenario"],"固定基线",year),
                    float(row["grain_yield_kg_ha"]),float(row["actual_irrigation_mm"]),
                    float(row["actual_nitrogen_kg_ha"]),value(row["etcp_mm"]),src))
    raw_headers=sorted(raw_headers)
    add("算法逐日原始数据",["站点","算法","种子","年份","来源",*raw_headers])
    for key,src in sorted(daily_paths.items()):
        i=n=0
        for row in read(src):
            i+=float(row["safe_action_amir"])
            n+=float(row["safe_action_anfer"])
            put("算法逐日原始数据",[*key,str(src),*[value(row.get(h)) for h in raw_headers]])
        record=records[key][1]
        assert abs(i-float(record["total_irrigation"]))<.11 and abs(n-float(record["total_n"]))<.11,(step,key)
    for site,years in sorted(selected_years.items()):
        src=reference/site/"seed_00/tables"/f"{site}_five_scenario_daily.csv"
        rows=iter(read(src))
        first=next(rows)
        name=f"{site}基线逐日"
        add(name,list(first))
        from itertools import chain
        for row in chain([first],rows):
            if row["scenario"]!="rl_candidate" and int(row["year"]) in years:
                put(name,[value(row[h]) for h in first])
    for ws,idx,width in tables.values():
        ws.autofilter(0,0,idx-1,width-1)
    workbook.close()
    check=load_workbook(path,read_only=True)
    assert all(check[name].max_row==idx for name,(_,idx,_) in tables.items())
    check.close()
    manifest.append([step,len(models),len(records),len(daily_paths),path.name])
    print(step,len(models),len(records),len(daily_paths),flush=True)
with (out/"checkpoint_index.csv").open("w",encoding="utf-8-sig",newline="") as stream:
    writer=csv.writer(stream)
    writer.writerow(["checkpoint_step","site_algorithm_seed","evaluated_seasons","daily_seasons","workbook"])
    writer.writerows(manifest)
