import csv
import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DESK = Path(__file__).resolve().parent
ROOT = DESK.parent
OUT = DESK / "051_rain_event_checkpoint_screen"
REMAINING = "--remaining" in sys.argv
MISSING = "--missing" in sys.argv
OTHER = "--a2c-sac" in sys.argv
ALL_STEPS = "--all-steps" in sys.argv or MISSING or OTHER
if REMAINING:
    OUT = DESK / "052_remaining_checkpoints"
if ALL_STEPS:
    OUT = DESK / "053_all_four_checkpoints_2023"
if MISSING:
    OUT = DESK / "054_missing_r3_ppo"
if OTHER:
    OUT = DESK / "055_a2c_sac_checkpoints_2023"
OUT.mkdir(exist_ok=True)
ONE_DAY = timedelta(days=1)
CASES = {"PPO": ("YC", "FQ"), "R3": ("SY", "YC")} if MISSING else {
    "PPO": ("HL", "LC", "SY"), "R3": ("FQ", "HL", "LC")
}


if OTHER:
    CASES = dict.fromkeys(("A2C", "SAC"), ("FQ", "HL", "LC", "SY", "YC"))


def read(path):
    with path.open(encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as target:
        writer = csv.DictWriter(target, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def plot_pair(site, method, ref, baseline, selected, rain, storm_days, step):
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True, layout="constrained")
    all_dates = sorted(rain)
    for ax, rows, label in zip(axes, (baseline, selected), (
        f"No forecast | seed {ref['seed']}, {ref['step']} steps",
        f"7-day forecast | seed 0, {step:,} steps",
    )):
        ax.bar(all_dates, [rain[d] for d in all_dates], color="#bad5e4", width=.8)
        ax.vlines(rows.keys(), 0, [r[0] for r in rows.values()], color="#b43d31")
        for d in storm_days:
            ax.axvspan(d - ONE_DAY * 1.45, d + ONE_DAY * .45, color="#c8b08c", alpha=.15)
        ax.set(title=label, ylabel="Water (mm)", ylim=(0, max(50, 1.08 * max(rain.values()))))
        n_axis = ax.twinx()
        n_axis.vlines(rows.keys(), 0, [r[1] for r in rows.values()], color="#50722d")
        n_axis.set(ylabel="N (kg/ha)", ylim=(0, 135))
        stress = ax.twinx()
        stress.spines["right"].set_position(("outward", 48))
        stress.plot(rows.keys(), [r[2] for r in rows.values()], color="#15668b", lw=.9)
        stress.plot(rows.keys(), [r[3] for r in rows.values()], color="#80548e", ls="--", lw=.9)
        stress.set(ylabel="Stress", ylim=(0, 1))
    fig.suptitle(f"{site} | {method} | 2023\nRain (blue bars), irrigation (red), N (green), water/N stress (blue/purple lines)\nShading: day before and day of rain >=25 mm")
    suffix = f"_{step}" if REMAINING or ALL_STEPS else ""
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{method}_{site}{suffix}_2023.{ext}", dpi=200)
    plt.close(fig)


paper = ROOT / "results/five_site_selected_policy_comparison"
refs = read(paper / "case_year_panels_seven_scenarios_2023_yc_sac_final/checkpoint_sources_and_events.csv")
screen, summaries, audit = [], [], []
for ref in refs:
    site, method = ref["site"], ref["method"]
    if site not in CASES.get(method, ()):
        continue
    baseline_rows = read(ROOT / ref["source"])
    rain = {date.fromisoformat(r["date"][:10]): float(r["rainfall_mm"]) for r in baseline_rows}
    baseline = {date.fromisoformat(r["date"][:10]): tuple(float(r[k]) for k in (
        "irrigation_executed_mm", "nitrogen_executed_kg_ha", "water_stress_index_wspd", "nitrogen_stress_index_nstd"
    )) for r in baseline_rows}
    annual_path = next(DESK.glob(f"050_*{chr(29256)}/{method}_{site}_*_2014_2023.csv"))
    annual = read(annual_path)
    paper_yield = float(annual[-1]["baseline_yield_kg_ha"])
    task = {"R3": "016", "PPO": "017", "A2C": "019", "SAC": "019"}[method]
    run = ROOT / f"five_site_masked_r3_forecast/runs_local_{task}_{site}/{method.lower()}/{site}/0/smoke"
    log_pattern = f"{site}_*.log"
    if task == "019":
        run = ROOT / f"five_site_masked_r3_forecast/runs_local_019/{method.lower()}/{site}/0"
        log_pattern = f"{method.lower()}_{site}_*.log"
    starts = {}
    for path in (DESK / f"{task}_logs").glob(log_pattern):
        lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        match = re.fullmatch(rf"{site} 0 (\d+)", lines[-1].strip()) if lines else None
        if match:
            dates = [json.loads(line[14:])["decision"] for line in lines if line.startswith("FORECAST_DATE ")]
            dates = [d for d in dates if d.startswith("2023-")]
            if len(dates) == 2:
                first, second = map(date.fromisoformat, dates)
                assert second - first == ONE_DAY
                starts[int(match[1])] = first
    candidates, trajectories = [], {}
    for path in run.glob("*/validation.csv"):
        vals = read(path)
        if {r["year"] for r in vals} != {str(y) for y in range(2014, 2024)} or any(r["run_status"] != "ok" for r in vals):
            continue
        val = next(r for r in vals if r["year"] == "2023")
        step = int(val["checkpoint_step"])
        assert step in starts, (site, method, step)
        changes = read(ROOT / val["daily_csv_path"])
        trajectories[step] = {starts[step] + i * ONE_DAY: tuple(float(r[k]) for k in (
            "safe_action_amir", "safe_action_anfer", "swfac", "nstres"
        )) for i, r in enumerate(changes)}
        y = float(val["final_grnwt"])
        candidates.append(dict(site=site, algorithm=method, step=step, yield_2023=y,
                               yield_change_pct=100 * (y/paper_yield-1), irrigation_mm=float(val["total_irrigation"]),
                               nitrogen_kg_ha=float(val["total_n"]), stress_days=int(val["swfac_days_gt_0p05"]),
                               mean_yield=mean(float(r["final_grnwt"]) for r in vals)))
    common = set(rain).intersection(*(set(v) for v in trajectories.values()))
    days = sorted(d for d in common if d - ONE_DAY in common and rain[d] >= 25)
    for candidate in candidates:
        irrigation = trajectories[candidate["step"]]
        hits = []
        for d in days:
            before, same = irrigation[d-ONE_DAY][0], irrigation[d][0]
            if before + same > 0:
                hits.append(d)
            audit.append(dict(site=site, algorithm=method, step=candidate["step"], rain_date=d,
                              rain_mm=rain[d], baseline_day_before=baseline[d-ONE_DAY][0], baseline_same_day=baseline[d][0],
                              forecast_day_before=before, forecast_same_day=same))
        candidate.update(events=len(days), hits=len(hits), hits_ge_50=sum(rain[d]>=50 for d in hits),
                         common_start=min(common), common_end=max(common),
                         max_rain_included=max(rain, key=rain.get) in common)
    eligible = [r for r in candidates if days and r["hits"] == 0 and r["yield_change_pct"] >= -5 and r["irrigation_mm"] > 0]
    ranked = sorted(eligible, key=lambda r: (abs(r["yield_change_pct"]), r["irrigation_mm"], r["nitrogen_kg_ha"], -r["step"]))
    best = ranked[0] if ranked else min(candidates, key=lambda r: (r["yield_change_pct"] < -5 or r["irrigation_mm"] == 0, r["hits"], abs(r["yield_change_pct"])))
    selected_step = best["step"]
    final = next(r for r in candidates if r["step"] == 100080)
    draw_steps = sorted(set(trajectories) - {selected_step, 100080}) if REMAINING else [selected_step]
    if ALL_STEPS:
        draw_steps = sorted(trajectories)
    for step in draw_steps:
        plot_pair(site, method, ref, baseline, trajectories[step], rain, days, step)
    summaries.append(dict(**best, passed=bool(ranked), passing_count=len(ranked), candidates=len(candidates),
                          baseline_hits=sum(baseline[d][0]+baseline[d-ONE_DAY][0]>0 for d in days),
                          final_hits=final["hits"], baseline_yield=paper_yield,
                          baseline_mean_yield=mean(float(r["baseline_yield_kg_ha"]) for r in annual),
                          baseline_irrigation=float(annual[-1]["baseline_irrigation_mm"]),
                          baseline_nitrogen=float(annual[-1]["baseline_nitrogen_kg_ha"])))
    screen.extend(sorted(candidates,key=lambda r:r["step"]))
write("all_checkpoints.csv", screen)
write("event_details.csv", audit)
write("selected.csv", summaries)
for item in summaries:
    print(item)
