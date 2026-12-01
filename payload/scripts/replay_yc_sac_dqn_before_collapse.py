import csv
import json
from pathlib import Path

root = Path.cwd()
out = root / "results/yc_sac_dqn_checkpoint_collapse_20261115"
out.mkdir(exist_ok=True)
setup = root / "experiments/yc_sac_seed1_diagnostic/diagnose.py"
scope = {"__file__": str(setup)}
prefix = setup.read_text(encoding="utf-8").split("run=root/")[0]
prefix = prefix.replace("out=Path(__file__).resolve().parent", "out=root/'results/yc_sac_dqn_checkpoint_collapse_20261115'")
exec(compile(prefix, str(setup), "exec"), scope)
batch, config, env_config, station, torch, SAC = [scope[k] for k in
    ("batch", "config", "env_config", "station", "torch", "SAC")]
torch.set_num_threads(1)
from strict_maskable_dqn_040 import StrictMaskableDQN

def saved(folder):
    result = {}
    for model in sorted(folder.glob("*/checkpoint.zip")):
        log = model.with_name("actions.jsonl")
        if not log.exists():
            continue
        with log.open("rb") as f:
            size = f.seek(0, 2)
            f.seek(max(0, size - 65536))
            line = f.read().splitlines()[-1]
        step = int(json.loads(line)["step"])
        assert step not in result, (step, result.get(step), model)
        result[step] = model
    return result

def evaluate(algo, step, path, years, phase):
    if algo == "DQN":
        model, actual = StrictMaskableDQN.load(path)
        assert step == actual
    else:
        model = SAC.load(path)
    for year in years:
        env = batch.base.make_env(config, env_config, station, year, 1,
                                  f"collapse_{algo}_{phase}_{step}_{year}", evaluation=True)
        water = nitrogen = 0
        events = []
        try:
            obs, _ = env.reset()
            for day in range(1, 400):
                mask = env.action_masks()
                if algo == "DQN":
                    action = model.select_action(obs, mask, step, deterministic=True)
                else:
                    action = int(model.predict(obs, action_masks=mask, deterministic=True)[0])
                obs, _, done, truncated, _ = env.step(action)
                assert not truncated
                i, n = (float(env.last_action_info[k]) for k in ("safe_action_amir", "safe_action_anfer"))
                water += i
                nitrogen += n
                if i or n:
                    events.append(f"{day}:I{i:g}/N{n:g}")
                if done:
                    break
            else:
                raise RuntimeError((algo,step,year))
            y = float(env.last_obs_dict["grnwt"])
            yield [algo, step, year, y, water, nitrogen, .158*y-1.1*water-.79*nitrogen,
                   "; ".join(events), str(path.relative_to(root))]
        finally:
            env.close()

folders = {"SAC": "five_site_literature_sac", "DQN": "yc_literature_dqn"}
headers = ["algorithm","step","year","yield_kg_ha","irrigation_mm","nitrogen_kg_ha","score","events","model"]
for algo, folder in folders.items():
    models = saved(root/"experiments"/folder/"runs/YC/1")
    timeline = []
    with (out/f"{algo}_screen.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        zero_streak = 0
        for step, model in sorted(models.items()):
            pair = list(evaluate(algo, step, model, (2014, 2018), "screen"))
            writer.writerows(pair)
            f.flush()
            zero = all(r[4] == 0 and r[5] == 0 for r in pair)
            timeline.append((step, zero, sum(r[6] for r in pair)/2))
            zero_streak = zero_streak+1 if zero else 0
            print(algo, step, zero, timeline[-1][2], flush=True)
            if zero_streak >= 3 and any(not item[1] for item in timeline):
                break
    first = next((i for i in range(len(timeline)-2) if all(x[1] for x in timeline[i:i+3])), len(timeline))
    candidates = [x for x in timeline[:first] if not x[1]]
    if candidates:
        best = max(candidates, key=lambda x:(x[2],-x[0]))[0]
        with (out/f"{algo}_best_before_collapse_ten_year.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            for row in evaluate(algo, best, models[best], range(2014,2024), "ten_year"):
                writer.writerow(row)
                f.flush()
        print(algo, "selected", best, "first sustained zero", timeline[first][0] if first<len(timeline) else None, flush=True)
