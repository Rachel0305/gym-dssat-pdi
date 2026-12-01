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
out = Path('results/sy_seed2_critical_irrigation_20261106').resolve()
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

from datetime import date, timedelta
from statistics import mean
import shutil

def plant_stress(path):
    data = {}
    header = None
    for line in path.read_text(errors='replace').splitlines():
        if line.startswith('@YEAR'):
            header = line[1:].split()
            data = {}
        elif header and line.split() and line.split()[0].isdigit():
            row = dict(zip(header, line.split()))
            if 'WSPD' in row:
                day = date(int(row['YEAR']), 1, 1) + timedelta(days=int(row['DOY'])-1)
                data[day] = float(row['WSPD'])
    return data

def window(year, day):
    start = pd.Timestamp(day.replace(year=year))
    raw = e1.raw_actionable_encoding(donors[year], start-pd.Timedelta(days=1), scales)
    return raw if raw['valid_days_next7'] == 7 else None

trajectories = {y:[json.loads(line) for line in p.read_text().splitlines()] for y,p in traces.items()}
stress = {y:plant_stress(ev/f'{y}_PlantGro.OUT') for y in traces}
candidates = []
for y, rows in trajectories.items():
    for row in rows:
        day = date.fromisoformat(row['date'][:10])
        prior = stress[y].get(day-timedelta(days=1), 0)
        if row['I'] <= 0 or prior <= 0:
            continue
        actual = window(y,day)
        if not actual or actual['rain_next3_mm'] < 10:
            continue
        dry = [k for k in donors if k != y and (w:=window(k,day)) and w['rain_next3_mm'] <= 1]
        if dry:
            candidates.append(dict(year=y,day=str(day),prior_wspd=prior,rain3=actual['rain_next3_mm'],donors=dry))
candidates.sort(key=lambda x:(-x['prior_wspd'],x['day']))
(out/'candidates.json').write_text(json.dumps(candidates,indent=2))
print('screened candidates',candidates,flush=True)
grid = setup_data['runtime']['discrete_actions']
doses = list(product(grid['irrigation_levels'],grid['nitrogen_levels']))
baseline = {int(x['year']):x for x in csv.DictReader((ev/'yearly_results.csv').open())}
results = []
seen = set()
for case in candidates:
    y = case['year']
    if y in seen or len(seen)==3:
        continue
    seen.add(y)
    target = date.fromisoformat(case['day'])
    env = setup_data['make'](y,f'delay_{y}',True)
    trials, records = [], []
    changed = False
    delivered = None
    try:
        obs,_ = env.reset()
        for step in range(260):
            day = pd.Timestamp(setup_data['check_observation'](env,obs)).date()
            mask = env.action_masks()
            def probs(x):
                with torch.inference_mode():
                    return model.policy.get_distribution(model.policy.obs_to_tensor(x)[0],action_masks=mask).distribution.probs.cpu().numpy()[0]
            p = probs(obs)
            action = int(p.argmax())
            i,n = doses[action]
            if day <= target:
                archived = trajectories[y][step]
                assert (str(day),action,i,n)==(archived['date'][:10],archived['action'],archived['I'],archived['N'])
            if day == target:
                for k in case['donors']:
                    enc = e1.normalize_actionable_encoding(window(k,day),scales)
                    alt = obs.copy()
                    alt[-12:] = [enc[f] for f in e1.NORM_FEATURES]
                    q = probs(alt)
                    trials.append(dict(donor=k,original=[i,n],alternative=doses[int(q.argmax())],tv=float(abs(q-p).sum()/2)))
                zero = doses.index((0,n))
                if not mask[zero]:
                    break
                postponed = i
                action = zero
                changed = True
            elif changed and delivered is None and day <= target+timedelta(days=3):
                restore = doses.index((postponed,n))
                if mask[restore]:
                    action = restore
                    delivered = str(day)
            obs,_,term,trunc,_=env.step(action)
            ai=env.last_action_info
            executed=(float(ai['safe_action_amir']),float(ai['safe_action_anfer']))
            assert executed == doses[action]
            records.append(dict(day=str(day),I=executed[0],N=executed[1]))
            assert not trunc
            if term:
                break
        result=dict(case,perturbations=trials,delivered=delivered,status='infeasible')
        if delivered:
            assert term
            tmp=Path(env.unwrapped._tmp_folder)
            for name in ('PlantGro.OUT','Summary.OUT'):
                shutil.copy2(tmp/name,out/f'{y}_delay_{name}')
            lines=(tmp/'Summary.OUT').read_text(errors='replace').splitlines()
            header=next(x for x in lines if x.startswith('@'))
            last=next(x for x in reversed(lines) if x.strip() and x.lstrip()[0].isdigit())
            def value(key):
                end=header.index(key)+len(key)
                return float(last[end-5:end])
            after=plant_stress(tmp/'PlantGro.OUT')
            days=[target+timedelta(days=j) for j in range(7)]
            for key,col in [('IRCM','I'),('NICM','N')]:
                assert abs(value(key)-sum(x[col] for x in records))<1e-4
            result.update(status='completed',delta_y=value('HWAM')-float(baseline[y]['yield_kg_ha']),
                delta_i=value('IRCM')-float(baseline[y]['irrigation_mm']),delta_n=value('NICM')-float(baseline[y]['nitrogen_kg_ha']),
                wspd_original=mean(stress[y][d] for d in days),wspd_delay=mean(after[d] for d in days))
        (out/f'{y}_actions.json').write_text(json.dumps(records,indent=2))
        results.append(result)
        print(result,flush=True)
    finally:
        env.close()
(out/'summary.json').write_text(json.dumps(results,indent=2))
