
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / "experiments/five_site_masked_r3/train.py"
arm = "forecast"
algorithm, site = sys.argv[1:]
if site not in ("LC", "YC", "FQ", "SY", "HL"):
    raise SystemExit("Unsupported station")
OUT = HERE / f"runs_local_019/{algorithm}"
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


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Unexpected runner interface: {old}")
    return source.replace(old, new, 1)


if algorithm not in ("a2c", "sac", "dqn", "d3qn"):
    raise SystemExit("Unsupported algorithm")
on_policy = algorithm == "a2c"
family = "ppo" if on_policy else "sac"
runner_directory = "five_site_literature_maskableppo" if on_policy else "five_site_literature_sac"
runner = ROOT / "experiments" / runner_directory / "scripts/train.py"
sys.path[:0] = [str(runner.parent), str(ROOT / "src")]
code = runner.read_text(encoding="utf-8-sig")
edits = {
    f'"experiments/{runner_directory}/runs"': repr(OUT.relative_to(ROOT).as_posix()),
    '        original_make = batch.base.make_env': '        original_make = wrap_local(batch.base.make_env)',
    '(validation[:1] if args.smoke else validation)': 'validation',
    'if model.num_timesteps >= target:': 'if model.num_timesteps >= target and target != 288:',
}
milestones = 'next(mark for mark in (288,25056,50112,75024,100080) if mark > (previous["step"] if previous else 0))'
if on_policy:
    edits.update({
        'rollout_steps * 2 * smoke_rollouts if args.smoke else 100000': milestones,
        'rollout_steps * smoke_rollouts if args.smoke else min(target - offset, rollout_steps * 20)': 'min(target - offset, rollout_steps * 20)',
        'pd.DataFrame(evaluated).to_csv': 'for result in evaluated:\n            result["algorithm"] = "MaskedA2C"\n        pd.DataFrame(evaluated).to_csv',
    })
else:
    edits['args.smoke_steps if args.smoke else 100000'] = milestones
    edits['"MaskedDiscreteSAC"'] = repr({"sac":"MaskedDiscreteSAC","dqn":"StrictMaskableDQN","d3qn":"MaskedDuelingDoubleDQN"}[algorithm])
    edits['f"discrete_sac_seed'] = 'f"' + algorithm + '_seed'
for old, new in edits.items():
    code = replace_once(code, old, new)
namespace = {"__file__": str(runner), "__name__": "forecast_019", "wrap_local": wrap_local}
exec(compile(code, str(runner), "exec"), namespace)

if on_policy:
    source = ROOT / "experiments/five_site_masked_a2c_8seed/train.py"
    definition = source.read_text(encoding="utf-8-sig").split("source = original.read_text", 1)[0]
    scope = {"__file__": str(source), "namespace": namespace}
    exec(compile(definition, str(source), "exec"), scope)
    namespace["LoggedPPO"] = scope["LoggedA2C"]
elif algorithm in ("dqn", "d3qn"):
    source = ROOT / "experiments/yc_literature_dqn/train.py"
    definition = source.read_text(encoding="utf-8-sig").split("source = ORIGINAL.read_text", 1)[0]
    scope = {"__file__": str(source)}
    exec(compile(definition, str(source), "exec"), scope)
    if algorithm == "d3qn":
        import torch
        from torch import nn
        import strict_maskable_dqn_040 as dqn
        from strict_double_dqn_132 import StrictDoubleDQN

        class DuelingNetwork(nn.Module):
            def __init__(self, observation_dim, action_dim, net_arch):
                super().__init__()
                layers = []
                width = observation_dim
                for units in net_arch:
                    layers.extend([nn.Linear(width, units), nn.ReLU()])
                    width = units
                self.encoder = nn.Sequential(*layers)
                self.value = nn.Linear(width, 1)
                self.advantage = nn.Linear(width, action_dim)

            def forward(self, x):
                features = self.encoder(x)
                advantage = self.advantage(features)
                return self.value(features) + advantage - advantage.mean(dim=-1, keepdim=True)

        dqn.QNetwork = DuelingNetwork
        scope["StrictMaskableDQN"] = StrictDoubleDQN
    namespace["ResumableSAC"] = scope["DQNRunner"]

sys.argv = [str(runner), site, "0"]
namespace["main"]()
