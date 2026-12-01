"""Plot saved annual metrics for YC seed4 checkpoint 75K vs four fixed baselines."""
from pathlib import Path
import sys
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PLOT_DIR = ROOT / "2V02" / "src" / "055_yca_lowIC_site_transfer"
sys.path.insert(0, str(PLOT_DIR))
import run_055_03_yca_lowIC_five_scenario_figures as plot

BASE = ROOT / "benchmark_results" / "055_03_yca_lowIC_055_00_yca_lowIC_expanded_action_maskableppo_auto_nstd050_minimal_five_scenario_figures_ckpt100000" / "tables"
PPO_DIR = ROOT / "results" / "yc_original_seed0_7_intermediate_evaluation_20261101" / "seed_4_ckpt_75000_capture_v2" / "evaluation" / "observed_weather" / "historical" / "ppo_seed_4"
OUT = ROOT / "2V02" / "deliverables" / "YC" / "historical" / "seed_04_ckpt_75000"
FIG = OUT / "figures"
TAB = OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

baseline = pd.read_csv(BASE / "055_03_yca_five_scenario_season_summary.csv", keep_default_na=False)
baseline = baseline[baseline.scenario.isin(plot.SCENARIOS[:-1])].copy()
baseline["year"] = pd.to_numeric(baseline["year"], errors="raise").astype(int)
ppo = pd.read_csv(PPO_DIR / "annual_resource_metrics.csv")
episode = pd.read_csv(PPO_DIR / "evaluation_episode_level.csv")
assert len(ppo) == 10 and ppo.year.nunique() == 10 and set(ppo.year) == set(range(2014, 2024))
assert len(episode) == 10 and set(episode.evaluation_weather_year.astype(int)) == set(range(2014, 2024))
assert (pd.to_numeric(episode["yield"], errors="raise").to_numpy() - ppo.grain_yield_kg_ha.to_numpy()).__abs__().max() < 1e-5
ppo_rows = pd.DataFrame({
    "station_code": "YCA", "site": "YC", "year": ppo.year.astype(int), "scenario": "rl_candidate",
    "grain_yield_kg_ha": ppo.grain_yield_kg_ha,
    "actual_irrigation_mm": ppo.total_irrigation_mm,
    "actual_nitrogen_kg_ha": ppo.total_n_kg_ha,
    "etcp_mm": ppo.ETCP_mm,
    "WP_ET_kg_m3": ppo.WP_ET_kg_m3,
    "PFP_N_kg_kg": ppo.PFP_N,
})
summary = pd.concat([baseline, ppo_rows], ignore_index=True)
for c in ["grain_yield_kg_ha", "actual_irrigation_mm", "actual_nitrogen_kg_ha", "etcp_mm", "WP_ET_kg_m3", "PFP_N_kg_kg"]:
    summary[c] = pd.to_numeric(summary[c], errors="coerce")
years = list(range(2014, 2024))
assert summary.groupby(["scenario", "year"]).size().eq(1).all()
assert summary.groupby("scenario").year.nunique().eq(10).all()
summary.to_csv(TAB / "five_scenario_annual_metrics_seed04_ckpt75000.csv", index=False)
plot.draw_grouped(summary, years, plot.METRIC_COLUMNS, FIG / "YC_seed04_ckpt75000_five_scenario_metrics_annual.png")
plot.draw_grouped(summary, years, plot.RESOURCE_COLUMNS, FIG / "YC_seed04_ckpt75000_five_scenario_management_annual.png")
(OUT / "annual_plot_provenance.json").write_text(json.dumps({
    "candidate": "YC historical PPO seed 4 checkpoint 75000",
    "candidate_annual_source": str(PPO_DIR.relative_to(ROOT)),
    "baseline_annual_source": str((BASE / "055_03_yca_five_scenario_season_summary.csv").relative_to(ROOT)),
    "years": years,
    "scenarios": plot.SCENARIOS,
    "candidate_endpoint_closure_checked": True,
    "candidate_daily_replay": "partial; stopped during 2019 after no completed snapshot for over 11 minutes",
    "figures_use_daily_growth_curves": False,
}, indent=2), encoding="utf-8")
print(summary.groupby("scenario")[["grain_yield_kg_ha", "actual_irrigation_mm", "actual_nitrogen_kg_ha", "WP_ET_kg_m3", "PFP_N_kg_kg"]].mean().to_string())
print(f"FIGURES: {FIG}")
