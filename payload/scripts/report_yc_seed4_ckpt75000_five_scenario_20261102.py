"""Five-scenario annual figures for YC historical seed4 checkpoint 75K."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "scripts" / "report_yc_seed08_five_scenario_20261101.py"
code = source.read_text(encoding="utf-8")
replacements = {
    "OUT=ROOT/'2V02/deliverables/YC/historical/seed_08';OUT.mkdir(exist_ok=False)": "OUT=ROOT/'2V02/deliverables/YC/historical/seed_04_ckpt_75000';OUT.mkdir(exist_ok=False)",
    "model_path=BATCH/'training/historical/ppo_seed_8/models/checkpoint_100000.zip'": "model_path=ROOT/'results/yc_random_weather_ppo/004_05/training/historical/ppo_seed_4/models/checkpoint_75000.zip'",
    "expected=pd.read_csv(BATCH/'evaluation/observed_weather/historical/ppo_seed_8/evaluation_episode_level.csv').set_index('evaluation_weather_year')": "expected=pd.read_csv(ROOT/'results/yc_original_seed0_7_intermediate_evaluation_20261101/seed_4_ckpt_75000_capture_v2/evaluation/observed_weather/historical/ppo_seed_4/evaluation_episode_level.csv').set_index('evaluation_weather_year')",
    "make_run_config('HISTORICAL_WEATHER',8,OUT)": "make_run_config('HISTORICAL_WEATHER',4,OUT)",
    "'HISTORICAL_WEATHER',8,'seed8_five_scenario'": "'HISTORICAL_WEATHER',4,'seed4_ckpt75000_five_scenario'",
    "seed8": "seed4_ckpt75000",
    "seed08": "seed04_ckpt75000",
    "seed=8": "seed=4",
    "Historical PPO seed 8": "Historical PPO seed 4 (75K checkpoint)",
}
for old, new in replacements.items():
    if old not in code:
        raise RuntimeError(f"Expected template fragment not found: {old}")
    code = code.replace(old, new)
namespace = {"__file__": str(Path(__file__).resolve()), "__name__": "__main__"}
exec(compile(code, str(source), "exec"), namespace)
