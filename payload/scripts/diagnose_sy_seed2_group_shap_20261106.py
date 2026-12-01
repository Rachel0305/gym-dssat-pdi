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
out = Path('results/sy_seed2_group_shap_20261106/attempt02').resolve()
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

from run_sya_lowIC_binary_timing_forecast_normalized_maskableppo_043_02 import BASE_OBS_NAMES
from math import factorial

groups = {
    'soil_water_stress': ['swfac','wtdep',*[f'sw_{i}' for i in range(1,10)]],
    'crop_phenology_growth': ['dap','dtt','grnwt','istage','rtdep','topwt','vstage','xlai'],
    'nitrogen_stress': ['nstres'],
    'management_history': ['cumsumfert','totir'],
    'observed_weather_ep': ['ep','srad','tmax'],
    'forecast_7d': list(setup_data['e1'].NORM_FEATURES),
}
names = BASE_OBS_NAMES + groups['forecast_7d']
assert sorted(names) == sorted(sum(groups.values(),[]))
indices = [[names.index(n) for n in g] for g in groups.values()]
grid = setup_data['runtime']['discrete_actions']
doses = np.array(list(product(grid['irrigation_levels'],grid['nitrogen_levels'])))
samples = []
for y, trace in traces.items():
    expected = [json.loads(l) for l in trace.read_text().splitlines()]
    env = setup_data['make'](y,f'shap_{y}',True)
    try:
        obs,_ = env.reset()
        for step,row in enumerate(expected):
            day = setup_data['check_observation'](env,obs)
            mask = np.asarray(env.action_masks(),dtype=bool)
            action = int(model.predict(obs,action_masks=mask,deterministic=True)[0])
            assert (str(day)[:10],action)==(row['date'][:10],row['action'])
            assert len(obs)==len(names)
            if step==0:
                state=env.unwrapped._state
                state = dict(state, **{f'sw_{i+1}': v for i,v in enumerate(state['sw'])})
                assert np.allclose(obs[:len(BASE_OBS_NAMES)],[float(state[k]) for k in BASE_OBS_NAMES],rtol=1e-5,atol=1e-5)
            samples.append((y,step,obs.copy(),mask.copy()))
            obs,_,term,trunc,_=env.step(action)
            ai=env.last_action_info
            assert (float(ai['safe_action_amir']),float(ai['safe_action_anfer']))==(row['I'],row['N'])
            assert bool(term)==(step==len(expected)-1) and not trunc
    finally:
        env.close()
    print(y,len(expected),flush=True)

g=len(indices)
coeff=np.zeros((g,1<<g))
for j in range(g):
    for subset in range(1<<g):
        if subset & (1<<j):continue
        k=subset.bit_count()
        w=factorial(k)*factorial(g-k-1)/factorial(g)
        coeff[j,subset]-=w
        coeff[j,subset|(1<<j)]+=w
rows=[]
for y,step,obs,mask in samples:
    adjustable=[len(set(doses[mask,j]))>1 for j in range(2)]
    if not any(adjustable):continue
    same_stage=[s for s in samples if s[0]!=y and s[2][names.index('istage')]==obs[names.index('istage')]]
    pool=same_stage or [s for s in samples if s[0]!=y]
    nearest=sorted(pool,key=lambda s:(abs(float(s[2][names.index('dap')]-obs[names.index('dap')])),s[0],s[1]))
    chosen={}
    for s in nearest:
        chosen.setdefault(s[0],s)
        if len(chosen)==3:break
    assert len(chosen)==3
    values=[]
    for donor_year,donor_step,donor,_ in chosen.values():
        batch=np.repeat(donor[None,:],1<<g,axis=0)
        for k in range(1<<g):
            for j,ix in enumerate(indices):
                if k & (1<<j):batch[k,ix]=obs[ix]
        with torch.inference_mode():
            tensor=model.policy.obs_to_tensor(batch)[0]
            probs=model.policy.get_distribution(tensor,action_masks=np.tile(mask,(len(batch),1))).distribution.probs.cpu().numpy()
        values.append(probs @ doses)
    v=np.mean(values,axis=0)
    shap=coeff @ v
    assert np.allclose(shap.sum(axis=0),v[-1]-v[0],atol=1e-5)
    for j,action_type in enumerate(('irrigation','nitrogen')):
        if adjustable[j]:
            for group,value in zip(groups,shap[:,j]):
                rows.append(dict(year=y,step=step,action=action_type,group=group,shap=float(value)))
with (out/'attributions.csv').open('x',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
ranking={}
for action in ('irrigation','nitrogen'):
    values={g:[abs(r['shap']) for r in rows if r['action']==action and r['group']==g] for g in groups}
    ranking[action]=sorted((dict(group=g,mean_abs=float(np.mean(v)),days=len(v)) for g,v in values.items()),key=lambda r:-r['mean_abs'])
(out/'ranking.json').write_text(json.dumps(dict(groups=groups,ranking=ranking),indent=2))
print(ranking,flush=True)

