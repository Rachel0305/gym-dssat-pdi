import csv
import json
import math
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import xlsxwriter
from openpyxl import load_workbook

out = Path("results/five_site_evaluation_archive")
out.mkdir(exist_ok=True)
path = out / "five_site_all_seeds_daily_evaluation.xlsx"
runs = {
    "PPO": ("experiments/five_site_literature_maskableppo/runs", 100080),
    "SAC": ("experiments/five_site_literature_sac/runs", 100000),
    "A2C": ("experiments/five_site_masked_a2c_8seed/runs", 100080),
    "R3": ("experiments/five_site_masked_r3/runs/r3", 100080),
    "DQN": ("experiments/yc_literature_dqn/runs", 100000),
}
sites = ["FQ", "HL", "LC", "SY", "YC"]
reference = Path("results/joint_ppo_daily_five_scenario_seed0-3_20261106")
sources = {}
evaluations = []
for method, (folder, steps) in runs.items():
    for pointer in sorted(Path(folder).glob("*/*/latest.json")):
        site, seed = pointer.parent.parent.name, int(pointer.parent.name)
        meta = json.loads(pointer.read_text(encoding="utf-8-sig"))
        if site not in sites or meta["step"] != steps:
            continue
        final = pointer.parent / meta["folder"]
        validation = final / "validation.csv"
        if not validation.exists():
            continue
        with validation.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["run_status"] != "ok":
                    continue
                year = int(row["year"])
                candidates = list(final.glob(f"daily_outputs/*/*_{year}_seed{seed}_*daily.csv"))
                assert len(candidates) == 1, (method,site,seed,year,candidates)
                key = (site, method, seed, year)
                assert key not in sources
                sources[key] = candidates[0]
                evaluations.append((key, validation, row))

def gallery(site, method, seed):
    if method == "A2C":
        base = Path("experiments/five_site_masked_a2c_8seed/five_scenario")
    else:
        base = Path("results/literature_ppo_sac_five_scenario")
    return base / method / site / f"seed_{seed:02d}/tables" / f"{site}_five_scenario_daily.csv"

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)

def value(v):
    if v is None or v == "":
        return None
    try:
        number = float(v)
    except (ValueError, TypeError):
        return v
    return number if math.isfinite(number) else None

def date(v):
    return datetime.fromisoformat(v).date().isoformat()

def number(row, key):
    result = value(row.get(key))
    return result if isinstance(result, (float,int)) else None

workbook = xlsxwriter.Workbook(path, {"constant_memory": True, "tmpdir": str(out.resolve()),
                                    "strings_to_formulas": False, "strings_to_urls": False})
head = workbook.add_format({"bold":True,"bg_color":"#214B61","font_color":"#FFFFFF"})
sheets = {}
def sheet(name, headers):
    ws = workbook.add_worksheet(name)
    ws.write_row(0,0,headers,head)
    ws.freeze_panes(1,4 if len(headers)>8 else 1)
    ws.set_column(0,len(headers)-1,17)
    sheets[name] = [ws,1,len(headers)]
    return ws

def put(name, row):
    ws, idx, width = sheets[name]
    assert len(row) == width
    ws.write_row(idx,0,row)
    sheets[name][1] += 1

sheet("说明", ["项目","说明"]).set_column(1,1,115)
for note in [
    ("范围","五站正式最终检查点评估。逐日明细分站；包含五算法中现有覆盖的种子、年份和四条基线。"),
    ("基线","四条固定参考情景按站年各收录一次，基线种子栏留空。"),
    ("缺测","空白表示该来源未输出或指标无定义；实际零投入保留数值 0。"),
    ("胁迫","SWFAC、NSTRES 与 WSPD、NSTD 分列保留。字段由来源决定。"),
    ("土壤水与氮","SWTD 为土壤水总量。氮胁迫指数与土壤氮存量意义不同；正式明细源未提供可统一汇总的氮存量。"),
    ("措施合并","同一策略日期有多条初始化日志时，灌溉和施氮求和，状态取当天最后一条。原始决策表保留原行。"),
    ("天气","提供源文件中的降雨、最高最低温和太阳辐射。日期为 ISO YYYY-MM-DD。"),
    ("原始决策","保留原始每日 CSV 的字段，包括奖励、动作、预算与掩码等。"),
    ("效率","WP_ET = 产量/(10×ETCP)，仅沿用已核验值。PFP_N = 产量/施氮量，零施氮留空。"),
]:
    put("说明", list(note))
sheet("覆盖及核对",["站点","策略","种子","年份","逐日行数","原始行数","灌溉_mm","施氮_kg_ha","灌溉差_mm","施氮差_kg_ha","来源","补充来源"])
summary_keys = sorted(set().union(*(row.keys() for _,_,row in evaluations)))
sheet("正式季节结果",["站点","策略","种子","年份","来源",*summary_keys])
for key, src, row in evaluations:
    put("正式季节结果",[*key,str(src),*[value(row.get(k)) for k in summary_keys]])
for name,src in [
    ("PPO_SAC效率",Path("results/literature_ppo_sac_five_scenario/all_seasons_with_efficiency.csv")),
    ("A2C效率",Path("experiments/five_site_masked_a2c_8seed/five_scenario/all_seasons_with_efficiency.csv"))
]:
    rows=iter(read(src))
    first=next(rows)
    sheet(name,list(first))
    put(name,[value(x) for x in first.values()])
    for row in rows:
        put(name,[value(row[h]) for h in first])

raw_keys=set()
for src in sources.values():
    with src.open(encoding="utf-8-sig", newline="") as stream:
        raw_keys.update(next(csv.reader(stream)))
raw_keys=sorted(raw_keys)
sheet("原始决策",["站点","策略","种子","年份","来源","源行号",*raw_keys])
season_map={key:row for key,_,row in evaluations}
columns=["站点","策略","种子","年份","日期","DAP","降雨_mm","太阳辐射_MJ_m2","最高温_C","最低温_C",
         "土壤水_SWTD_mm","水胁迫_SWFAC","水胁迫_WSPD","氮胁迫_NSTRES","氮胁迫_NSTD",
         "灌溉_mm","施氮_kg_ha","籽粒_kg_ha","生物量_kg_ha","源记录数","主来源","补充来源"]
for site in sites:
    name=site+"A逐日"
    sheet(name,columns)
    for key,src in sorted(sources.items()):
        if key[0]!=site:
            continue
        _,method,seed,year=key
        raw=defaultdict(list)
        extra=gallery(site,method,seed)
        joined={}
        if extra.exists():
            for row in read(extra):
                if row["scenario"]=="rl_candidate" and int(row["year"])==year:
                    joined[date(row["date"])]=row
        for idx,row in enumerate(read(src),start=2):
            raw[date(row["date"])].append(row)
            put("原始决策",[*key,str(src),idx,*[value(row.get(k)) for k in raw_keys]])
        total_i=total_n=0
        for day,group in sorted(raw.items()):
            r=group[-1]
            g=joined.get(day,{})
            i=sum(number(x,"safe_action_amir") or 0 for x in group)
            n=sum(number(x,"safe_action_anfer") or 0 for x in group)
            if "safe_action_amir" not in r or "safe_action_anfer" not in r:
                raise ValueError((key, list(r)))
            total_i+=i
            total_n+=n
            put(name,[*key,day,number(r,"dap"),number(r,"rain"),number(r,"srad"),number(r,"tmax"),number(r,"tmin"),
                      number(g,"soil_water_mm"),number(r,"swfac"),number(g,"water_stress_index_wspd"),number(r,"nstres"),
                      number(g,"nitrogen_stress_index_nstd"),i,n,number(r,"grnwt"),number(r,"topwt"),
                      len(group),str(src),str(extra) if g else None])
        v=season_map[key]
        diff_i=total_i-float(v["total_irrigation"])
        diff_n=total_n-float(v["total_n"])
        assert abs(diff_i)<.11 and abs(diff_n)<.11, (key,diff_i,diff_n)
        put("覆盖及核对",[*key,len(raw),sum(map(len,raw.values())),total_i,total_n,diff_i,diff_n,
                       str(src),str(extra) if joined else None])
    src=reference/site/"seed_00/tables"/f"{site}_five_scenario_daily.csv"
    baseline=defaultdict(list)
    for row in read(src):
        if row["scenario"]!="rl_candidate":
            baseline[(row["scenario"],int(row["year"]))].append(row)
    for (policy,year),rows in sorted(baseline.items()):
        days=set()
        for r in rows:
            day=date(r["date"])
            assert day not in days,(site,policy,year,day)
            days.add(day)
            put(name,[site,policy,None,year,day,number(r,"dap"),number(r,"rainfall_mm"),None,
                      number(r,"tmax_c"),number(r,"tmin_c"),number(r,"soil_water_mm"),None,
                      number(r,"water_stress_index_wspd"),None,number(r,"nitrogen_stress_index_nstd"),
                      number(r,"irrigation_executed_mm"),number(r,"nitrogen_executed_kg_ha"),
                      number(r,"grain_yield_kg_ha"),number(r,"biomass_kg_ha"),1,str(src),None])
        put("覆盖及核对",[site,policy,None,year,len(rows),len(rows),
            sum(number(r,"irrigation_executed_mm") or 0 for r in rows),
            sum(number(r,"nitrogen_executed_kg_ha") or 0 for r in rows),None,None,str(src),None])
for name,(ws,rows,width) in sheets.items():
    if name!="说明":
        ws.autofilter(0,0,rows-1,width-1)
    if name.endswith("逐日"):
        ws.set_column(20,21,55)
workbook.close()
check=load_workbook(path,read_only=True)
for name, (_,rows,width) in sheets.items():
    assert check[name].max_row==rows and check[name].max_column==width
check.close()
print(len(sources), {name: rows-1 for name,(_,rows,_) in sheets.items()})
