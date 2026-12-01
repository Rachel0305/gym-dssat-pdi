"""Read-only baseline evidence audit; no pickle, torch, environment or simulation."""
from pathlib import Path
import csv
import hashlib
import json
import statistics
import traceback
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/sy_forecast_baseline_review_083_20261022'

def read(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def sha(p):
    p = p.resolve()
    assert p.is_relative_to(ROOT)
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(262144), b''):
            h.update(chunk)
    return h.hexdigest()

def dump(name, obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    evidence = {}
    records, metadata = [], []
    for seed in range(8):
        run = ROOT/'benchmark_results'/('046_10_sya_originIC_expanded_action_maskableppo' if seed == 0 else f'231_sy_seed{seed}_sya_originIC_expanded_action_maskableppo_seed{seed}_extension')
        candidates = sorted((run/'evaluation').glob('*checkpoint_validation_summary.csv'))
        prefix = '046_10' if seed == 0 else f'231_sy_seed{seed}'
        preferred = run/'evaluation'/f'{prefix}_checkpoint_validation_summary.csv'
        summary = preferred if preferred.exists() else next(p for p in candidates if p.name.startswith('032_22_'))
        selected = [r for r in read(summary) if int(r['checkpoint_step'])==100000 and int(r['seed'])==seed and r['station_code']=='SYA']
        assert sorted(int(r['year']) for r in selected)==list(range(2014,2024)), summary
        evidence[summary.relative_to(ROOT).as_posix()] = sha(summary)
        model = run/'models/SYA'/f'SYA_half_split_stress_aware_maskableppo_seed{seed}_ckpt100000.zip'
        evidence[model.relative_to(ROOT).as_posix()] = sha(model)
        with zipfile.ZipFile(model) as z:
            data = json.loads(z.read('data'))
            version = z.read('_stable_baselines3_version').decode() if '_stable_baselines3_version' in z.namelist() else None
            system = z.read('system_info.txt').decode() if 'system_info.txt' in z.namelist() else None
        # Only JSON primitives from the archive: never unpickle observation_space/policy.
        metadata.append(dict(seed=seed,model=model.relative_to(ROOT).as_posix(),sb3_version=version,system_info=system,scalars={k:data.get(k) for k in ['num_timesteps','n_steps','batch_size','n_epochs','seed','_n_updates','_total_timesteps','normalize_advantage']},policy_kwargs=data.get('policy_kwargs'),observation_space_serialized_string=data.get('observation_space',{}).get('observation_space') if isinstance(data.get('observation_space'),dict) else None))
        for row in selected:
            y, i, n = map(float,[row['final_grnwt'],row['total_irrigation'],row['total_n']])
            records.append(dict(seed=seed,year=int(row['year']),yield_kg_ha=y,irrigation_mm=i,nitrogen_kg_ha=n,PFP_N=None if n==0 else y/n,source=summary.relative_to(ROOT).as_posix()))
    means=[]
    for seed in range(8):
        q=[r for r in records if r['seed']==seed]
        row={'seed':seed}
        for key in ['yield_kg_ha','irrigation_mm','nitrogen_kg_ha','PFP_N']:
            v=[r[key] for r in q if r[key] is not None]
            row[key]=statistics.mean(v) if v else None
        means.append(row)
    distribution={key:dict(mean=statistics.mean(r[key] for r in means),sample_sd=statistics.stdev(r[key] for r in means),minimum=min(r[key] for r in means),maximum=max(r[key] for r in means)) for key in ['yield_kg_ha','irrigation_mm','nitrogen_kg_ha','PFP_N']}
    for name, rows in [('baseline_80_seed_year_rows.csv',records),('baseline_eight_seed_means.csv',means)]:
        with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for p in [ROOT/'configs/046_10_sya_originIC_expanded_action_maskableppo.json',ROOT/'src/run_five_site_half_split_stress_aware_maskableppo_batch_032_22.py',ROOT/'src/run_sya_originIC_expanded_action_maskableppo_046_10.py',ROOT/'src/run_sya_lowIC_binary_timing_maskableppo_042_10.py',Path(__file__)]:
        evidence[p.relative_to(ROOT).as_posix()]=sha(p)
    dump('archive_metadata.json',metadata)
    dump('baseline_distribution.json',dict(status='offline_archived_training_evaluations_only',n_seeds=8,n_years=10,seed_mean_distribution=distribution,seed0=means[0],notes=['Not the rounded five-scenario plotting means. Do not mix sources until their differences are reconciled.','Metadata and source inspection do not prove live wrapper identity or date alignment.','Same numeric seed is not matched initialization after adding input dimensions.']))
    dump('source_sha256.json',evidence)
    print(json.dumps(dict(status='offline_audit_complete',baseline=distribution['yield_kg_ha'],model_steps=[r['scalars']['num_timesteps'] for r in metadata]),ensure_ascii=False))

if __name__=='__main__':
    OUT.mkdir(exist_ok=False)
    try: main()
    except Exception:
        dump('FAILED.json',dict(traceback=traceback.format_exc(),simulation_started=False));raise
