import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / "experiments/five_site_masked_r3/train.py"
arm = "forecast"
site = sys.argv[1]
if site not in ("LC", "YC", "FQ", "SY", "HL"):
    raise SystemExit("Unsupported station")
OUT = HERE / f"runs_local_017_{site}"
sys.path.insert(0, str(HERE))
import forecast_observation as forecast_obs
from forecast_observation import SevenDayRainObservation
from forecast_rain import read_wth_rows

suffix = "_lowIC_manual" if site in ("LC", "YC", "HL") else ""
input_root = ROOT / "DSSAT_auto_validation" / f"multisite_new_cultivar_inputs_013{suffix}" / site
paths = [input_root / f"CN{site}{year % 100:02d}01.WTH" for year in range(2004, 2024)]
weather = read_wth_rows(paths)

def wrap_local(make_env):
    def make(config, env_config, station, year, seed, run_tag, evaluation=False):
        raw = make_env(config, env_config, station, year, seed, run_tag, evaluation)
        row = next(row for row in env_config["observed_years"][station] if int(row["year"]) == int(year))
        forecast_obs.BASE_DIM = raw.observation_space.shape[0]
        forecast_obs.ENHANCED_DIM = forecast_obs.BASE_DIM + 7
        try:
            env = SevenDayRainObservation(raw, weather, row["planting_date"])
        except Exception:
            raw.close()
            raise

        from datetime import timedelta
        original = env._augment
        count = 0

        def augment(obs, info=None):
            nonlocal count
            result = original(obs, info)
            if count < 2:
                mask = env.action_masks()
                print("FORECAST_DATE", json.dumps({
                    "last_observed": str(env.last_observed_date),
                    "decision": str(env.decision_date),
                    "window": list(map(str, env.forecast_dates)),
                    "rain_mm": env.forecast_rain_mm,
                    "mask": [bool(item) for item in mask],
                    "raw_yrdoy": str(env._calendar_state(info).get("yrdoy")),
                    "planting_date": str(env.planting_date),
                }), flush=True)
                count += 1
            return result

        raw_env = env.unwrapped
        env.env.training_year = env.planting_date.year
        env._calendar_state = lambda info=None: raw_env._state
        env._augment = augment
        return env
    return make

spec = importlib.util.spec_from_file_location("local_r3_base", BASE)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
source = BASE.read_text(encoding="utf-8-sig")
for old, new in {
    'experiments/five_site_masked_r3/runs/{mode}': f'five_site_masked_r3_forecast/{OUT.name}/{{mode}}',
    '    exec(compile(source, str(RUNNER), "exec"), namespace)': (
        '    marker = "        original_make = batch.base.make_env"\n'
        '    assert source.count(marker) == 1\n'
        '    source = source.replace(marker, marker + "\\n        original_make = wrap_local(original_make)")\n'
        '    namespace["wrap_local"] = wrap_local\n'
        '    exec(compile(source, str(RUNNER), "exec"), namespace)'
    ),
}.items():
    if source.count(old) != 1:
        raise RuntimeError(f"Baseline interface changed: {old}")
    source = source.replace(old, new)
base.wrap_local = wrap_local

def compile_runner(code, filename, mode):
    if Path(filename) == base.RUNNER:
        for old, new in {
            'rollout_steps * 2 * smoke_rollouts if args.smoke else 100000': 'next(mark for mark in (25056,50112,75024,100080) if mark > (previous["step"] if previous else 0))',
            'rollout_steps * smoke_rollouts if args.smoke else min(target - offset, rollout_steps * 20)': 'min(target - offset, rollout_steps * 20)',
            '(validation[:1] if args.smoke else validation)': 'validation',
        }.items():
            if code.count(old) != 1:
                raise RuntimeError(old)
            code = code.replace(old, new)
    return compile(code, filename, mode)

base.compile = compile_runner
source = source.replace('namespace["LoggedPPO"] = make_r3(namespace, smoke)', 'namespace["LoggedPPO"] = make_r3(namespace, False)')
exec(compile(source, str(BASE), "exec"), base.__dict__)
sys.argv = [str(BASE), "ppo", site, "0", "--smoke"]
base.main()