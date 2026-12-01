import csv
import hashlib
import json
import random
from pathlib import Path

from weather_ppo_adapter_20261104 import setup
from ppo_optimization_logging_104 import LoggedMaskablePPO

root = Path('results/weather_ppo_manual/joint_ppo_trial01')
archive = root / 'runs/SY/joint/seed2/formal'
out = Path('results/sy_joint_seed2_forecast_smoke_20261106/attempt03').resolve()
out.mkdir(parents=True, exist_ok=True)
plan = json.loads((root / 'effective_plan.json').read_text())
spec = plan['sites']['SY']
setup_data = setup(plan, spec, 'SY', 2, out)
np, pd, torch = (setup_data[k] for k in ('np', 'pd', 'torch'))
torch.set_num_threads(1)
model_file = archive / 'final_model.zip'
model = LoggedMaskablePPO.load(model_file, device='cpu')
model.policy.set_training_mode(False)
ev = archive / 'evaluation'
trace = ev / '2014_steps.jsonl'
expected = [json.loads(line) for line in trace.read_text().splitlines()]
scales = setup_data['cfg']['forecast_features']['scales']
e1 = setup_data['e1']
read_weather = setup_data['read_actual_wth'] if 'read_actual_wth' in setup_data else None
from sy_forecast_calendar_driver_085 import read_actual_wth
sources = {y: next((ev / f'rendered_inputs/SYA/{y}/eval_{y}').glob('*.WTH')) for y in range(2015, 2024)}
(out/'source_sha256.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [model_file,trace,*sources.values()]},indent=2))
donors = {y: pd.DataFrame([dict(date=pd.Timestamp(d), **v) for d, v in read_actual_wth(p).items()]) for y, p in sources.items()}
rng = random.Random(20261106)
records = []
env = setup_data['make'](2014, 'forecast_smoke_2014', True)
try:
    obs, _ = env.reset()
    for index, row in enumerate(expected):
        date = pd.Timestamp(setup_data['check_observation'](env, obs))
        mask = env.action_masks()
        def probabilities(x):
            with torch.inference_mode():
                tensor = model.policy.obs_to_tensor(x)[0]
                dist = model.policy.get_distribution(tensor, action_masks=mask)
                return dist.distribution.probs.cpu().numpy()[0]
        p = probabilities(obs)
        action = int(p.argmax())
        assert (date.strftime('%Y-%m-%d'), action) == (row['date'][:10], row['action']), (index, date, action, row)
        wet = env.last_raw_forecast_features['rain_days_next7'] > 0
        for y in rng.sample(sorted(donors), 3):
            start = date.replace(year=y)
            weather = donors[y]
            raw = e1.raw_actionable_encoding(weather, start - pd.Timedelta(days=1), scales)
            assert raw['valid_days_next7'] == 7
            normalized = e1.normalize_actionable_encoding(raw, scales)
            alt = obs.copy()
            alt[-12:] = [normalized[k] for k in e1.NORM_FEATURES]
            q = probabilities(alt)
            records.append(dict(step=index,date=str(date.date()),donor_start=str(start.date()),legal=int(np.sum(mask)),
                original_wet=wet,forecast_changed=bool(np.any(alt[-12:] != obs[-12:])),
                action=action,alt_action=int(q.argmax()),tv=float(abs(p-q).sum()/2)))
        obs, _, term, trunc, _ = env.step(action)
        ai = env.last_action_info
        assert abs(float(ai['safe_action_amir'])-row['I']) < 1e-6
        assert abs(float(ai['safe_action_anfer'])-row['N']) < 1e-6
        assert bool(term) == (index == len(expected)-1) and not trunc
finally:
    env.close()
with (out/'decisions.csv').open('x', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=records[0])
    writer.writeheader()
    writer.writerows(records)
eligible = [r for r in records if r['legal'] > 1 and r['forecast_changed']]
assert eligible
summary = dict(replayed=len(expected),trials=len(records),eligible=len(eligible),
    forced_steps=sum(r['legal']==1 for r in records[::3]),
    flips=sum(r['action']!=r['alt_action'] for r in eligible),
    mean_tv=sum(r['tv'] for r in eligible)/len(eligible),max_tv=max(r['tv'] for r in eligible))
(out/'summary.json').write_text(json.dumps(summary, indent=2))
print(summary)


