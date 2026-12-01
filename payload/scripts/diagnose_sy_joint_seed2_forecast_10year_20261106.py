import csv
from itertools import product
import hashlib
import json
import random
from pathlib import Path

from weather_ppo_adapter_20261104 import setup
from ppo_optimization_logging_104 import LoggedMaskablePPO

root = Path('results/weather_ppo_manual/joint_ppo_trial01')
archive = root / 'runs/SY/joint/seed2/formal'
out = Path('results/sy_joint_seed2_forecast_10year_20261106').resolve()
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
traces = {y: ev / f'{y}_steps.jsonl' for y in range(2014, 2024)}
scales = setup_data['cfg']['forecast_features']['scales']
e1 = setup_data['e1']
from sy_forecast_calendar_driver_085 import read_actual_wth
sources = {y: next((ev / f'rendered_inputs/SYA/{y}/eval_{y}').glob('*.WTH')) for y in range(2014, 2024)}
(out/'source_sha256.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [model_file,*traces.values(),*sources.values()]},indent=2))
donors = {y: pd.DataFrame([dict(date=pd.Timestamp(d), **v) for d, v in read_actual_wth(p).items()]) for y, p in sources.items()}
rng = random.Random(20261106)
records = []
grid = setup_data['runtime']['discrete_actions']
doses = list(product(grid['irrigation_levels'], grid['nitrogen_levels']))
for year, trace in traces.items():
    expected = [json.loads(line) for line in trace.read_text().splitlines()]
    env = setup_data['make'](year, f'forecast_replay_{year}', True)
    try:
        obs, _ = env.reset()
        for index, row in enumerate(expected):
            date = pd.Timestamp(setup_data['check_observation'](env, obs))
            mask = env.action_masks()
            assert len(mask) == len(doses)
            can_adjust_i = len({doses[j][0] for j in np.flatnonzero(mask)}) > 1
            def probabilities(x):
                with torch.inference_mode():
                    tensor = model.policy.obs_to_tensor(x)[0]
                    dist = model.policy.get_distribution(tensor, action_masks=mask)
                    return dist.distribution.probs.cpu().numpy()[0]
            p = probabilities(obs)
            action = int(p.argmax())
            assert (date.strftime('%Y-%m-%d'), action) == (row['date'][:10], row['action']), (index, date, action, row)
            wet = env.last_raw_forecast_features['rain_days_next7'] > 0
            for y in rng.sample([y for y in sorted(donors) if y != year], 3):
                start = date.replace(year=y)
                weather = donors[y]
                raw = e1.raw_actionable_encoding(weather, start - pd.Timedelta(days=1), scales)
                assert raw['valid_days_next7'] == 7
                normalized = e1.normalize_actionable_encoding(raw, scales)
                alt = obs.copy()
                alt[-12:] = [normalized[k] for k in e1.NORM_FEATURES]
                q = probabilities(alt)
                alt_action = int(q.argmax())
                records.append(dict(year=year, step=index,date=str(date.date()),donor_start=str(start.date()),legal=int(np.sum(mask)),
                    original_wet=wet, donor_wet=raw['rain_days_next7'] > 0, can_adjust_i=can_adjust_i,forecast_changed=bool(np.any(alt[-12:] != obs[-12:])),
                    action=action,alt_action=alt_action, delta_i=doses[alt_action][0]-doses[action][0], delta_n=doses[alt_action][1]-doses[action][1],tv=float(abs(p-q).sum()/2)))
            obs, _, term, trunc, _ = env.step(action)
            ai = env.last_action_info
            assert doses[action] == (row['I'], row['N']), (action, doses[action], row)
            assert abs(float(ai['safe_action_amir'])-row['I']) < 1e-6
            assert abs(float(ai['safe_action_anfer'])-row['N']) < 1e-6
            assert bool(term) == (index == len(expected)-1) and not trunc
    finally:
        env.close()
    print(f'{year}: replayed {len(expected)}', flush=True)
with (out/'decisions.csv').open('x', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=records[0])
    writer.writeheader()
    writer.writerows(records)

def summarize(rows):
    eligible = [r for r in rows if r['legal'] > 1 and r['forecast_changed']]
    rain = [r for r in eligible if r['can_adjust_i'] and r['original_wet'] != r['donor_wet']]
    def metrics(group):
        tv = [r['tv'] for r in group]
        return dict(trials=len(group), days=len({r['date'] for r in group}),
                    flips=sum(r['action'] != r['alt_action'] for r in group),
                    irrigation_flips=sum(r['delta_i'] != 0 for r in group),
                    nitrogen_flips=sum(r['delta_n'] != 0 for r in group),
                    mean_tv=sum(tv)/len(tv) if tv else None, max_tv=max(tv, default=None))
    return dict(replayed=len(rows)//3, forced_steps=sum(r['legal']==1 for r in rows)//3,
                all_trials=len(rows), eligible=metrics(eligible), rain_flip_irrigation_choice=metrics(rain))
summary = {'all': summarize(records), 'years': {y: summarize([r for r in records if r['year']==y]) for y in traces}}
(out/'summary.json').write_text(json.dumps(summary,indent=2))
print(summary['all'],flush=True)
