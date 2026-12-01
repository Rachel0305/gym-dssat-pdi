"""Offline-only provenance snapshot for literature-informed design; stdlib only."""
from pathlib import Path
import csv
import hashlib
import json
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/sy_perfect_forecast_design_082_20261022'

def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def save(name, obj):
    (OUT/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')

def digest(p):
    p = p.resolve()
    assert p.is_relative_to(ROOT)
    h = hashlib.sha256()
    with p.open('rb') as f:
        for part in iter(lambda: f.read(262144), b''):
            h.update(part)
    return h.hexdigest()

def main():
    run = ROOT/'benchmark_results/143E2_sya_originIC_dual_branch_weather_reader_5k'
    cp = run/'configs/143E2_sya_originIC_dual_branch_weather_reader_5k.json'
    config = load(cp)
    assert config == load(run/'143E2_run_manifest.json')['config']
    model = run/'models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt5000.zip'
    assert digest(model) == '4dd74a8486c994aa2984090e5c53c1494970c064430cb33468574028feacf23b'
    runtime = load(ROOT/'results/sy2014_corrected_replay_079_20261022/effective_runtime_config.json')
    ppo = runtime['ppo']
    assert ppo['n_steps'] == 144
    baseline = ROOT/'benchmark_results/144E2_sya_originIC_dual_branch_weather_reader_10k_seed0/evaluation/144E2_checkpoint_validation_summary.csv'
    with baseline.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    historical = []
    for ckpt in sorted({int(r['checkpoint_step']) for r in rows}):
        q = [r for r in rows if int(r['checkpoint_step']) == ckpt]
        assert len(q) == 10
        historical.append(dict(checkpoint=ckpt, mean_yield_kg_ha=sum(float(r['final_grnwt']) for r in q)/10, mean_irrigation_mm=sum(float(r['total_irrigation']) for r in q)/10, mean_nitrogen_kg_ha=sum(float(r['total_n']) for r in q)/10, interpretation='archived summary only; no new reproduction or proof of convergence'))
    files = [cp, model, run/'143E2_run_manifest.json', baseline,
             ROOT/'results/sy2014_corrected_replay_079_20261022/effective_runtime_config.json',
             ROOT/'src/run_sya_lowIC_binary_timing_maskableppo_042_10.py',
             ROOT/'src/run_141E1_sya_actionable_weather_encoding_smoke2k.py',
             ROOT/'src/run_142E2_sya_dual_branch_weather_reader_smoke2k.py',
             ROOT/'src/forecast_engineered_observation_056_057.py',
             ROOT/'configs/046_10_sya_originIC_expanded_action_maskableppo.json',
             ROOT/'docs/2026-10-22_082_perfect_forecast_literature_notes.md',
             ROOT/'prompts/2026-10-22_082_sy_perfect_forecast_information_value_design.md', Path(__file__)]
    save('source_sha256.json', {p.relative_to(ROOT).as_posix():digest(p) for p in files})
    save('design_manifest.json', dict(status='design_only_no_simulation_or_training', authorization='literature_and_design_only', station='SYA', arms=['C0','CLIM','PF7'], initial_seed=0, train_years=config['scope']['train_years'], historical_validation_years=config['scope']['validation_years'], untouched_test_available_verified=False, forecast_horizon_days=7, original_ppo=ppo, smoke_actual_steps_per_arm=2016, formal_actual_checkpoint_steps=[25056,50112,75024,100080], total_actual_training_steps_proposed=306288, proposed_reproduction_rollouts=2, proposed_smoke_evaluation_rollouts=9, proposed_formal_evaluation_rollouts=120, proposed_total_nontraining_rollouts=131, optional_seed_expansion_authorized=False, rng_matching='requires dedicated exogenous year schedule independent of policy RNG', historical_144E2_summary=historical, remaining_preflight=['decision-day timing', 'CLIM table completeness', 'full contract and wrapper audit', 'new runtime config equivalence', 'initial weights and year schedule match', 'resource estimate from future smoke'], conclusions='A seed0 fixed-budget comparison is a screening experiment, not general forecast value or 80-policy confirmation.'))
    print('Offline design snapshot passed. No simulator, torch, PPO or container invoked.')

if __name__ == '__main__':
    OUT.mkdir(exist_ok=False)
    try:
        main()
    except Exception:
        save('FAILED.json', dict(error=traceback.format_exc(), simulation_started=False))
        raise
