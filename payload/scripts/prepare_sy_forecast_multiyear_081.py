"""Standard-library-only evidence audit and plan preparation. Never imports DSSAT/PPO."""
from pathlib import Path
import csv
import hashlib
import json
import math
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/sy_forecast_multiyear_081_preparation_20261022'

def read_json(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def rows(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def sha(p):
    p = p.resolve()
    assert p.is_relative_to(ROOT)
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(262144), b''):
            h.update(b)
    return h.hexdigest()

def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')

def main():
    a = ROOT / 'results/sy2014_corrected_replay_079_20261022'
    b = ROOT / 'results/sy2014_forecast_permutation_080_20261022'
    checked = {}
    for directory in (a, b):
        for relative, expected in read_json(directory / 'source_sha256.json').items():
            actual = sha(ROOT / relative)
            assert actual == expected, relative
            checked[relative] = actual
    x, y = rows(a / 'replay_steps.csv'), rows(b / 'replay_steps.csv')
    archived = rows(ROOT / 'benchmark_results/143E2_sya_originIC_dual_branch_weather_reader_5k/daily_outputs/SYA/SYA_2014_seed0_ckpt5000_daily.csv')
    assert len(x) == len(y) == len(archived) == 144
    for new, old in zip(x, archived):
        assert int(new['action']) == int(float(old['requested_discrete_action_index']))
        assert int(float(new['mask_valid_action_count'])) == int(float(old['mask_valid_action_count']))
        for key, oldkey in [('safe_irrigation_mm', 'safe_action_amir'), ('safe_nitrogen_kg_ha', 'safe_action_anfer')]:
            assert abs(float(new[key]) - float(old[oldkey])) <= 1e-6
    mapping = read_json(b / 'permutation_fixed_before_replay.json')['donor_step']
    assert sorted(mapping) == list(range(144))
    for i, r in enumerate(y):
        assert int(r['donor_step']) == mapping[i]
        for k in range(12):
            assert math.isclose(float(r[f'supplied_forecast_{k}']), float(x[mapping[i]][f'obs_{25+k}']), abs_tol=1e-6, rel_tol=1e-6)
    eligible = [r for r in y if int(r['legal_actions']) > 1]
    changed = sum(int(r['action']) != int(r['real_forecast_action_same_state']) for r in eligible)
    trajectory = sum(int(p['action']) != int(q['action']) for p, q in zip(x, y))
    assert (len(eligible), changed, trajectory) == (40, 1, 2)
    result = read_json(b / 'result.json')
    for data, expected in [(x, read_json(a / 'verification_corrected.json')), (y, result)]:
        assert math.isclose(float(data[-1]['post_grain_yield']), expected['yield_kg_ha'], abs_tol=1e-6)
        for field, key in [('safe_irrigation_mm', 'irrigation_mm'), ('safe_nitrogen_kg_ha', 'nitrogen_kg_ha')]:
            assert math.isclose(sum(float(r[field]) for r in data), expected[key], abs_tol=1e-6)
    summary_path = ROOT / 'benchmark_results/143E2_sya_originIC_dual_branch_weather_reader_5k/evaluation/143E2_checkpoint_validation_summary.csv'
    summary = [r for r in rows(summary_path) if int(r['checkpoint_step']) == 5000 and int(r['seed']) == 0 and r['station_code'] == 'SYA']
    years = sorted(int(r['year']) for r in summary)
    assert len(set(years)) == len(years) and len(years) >= 3
    selected = [years[0], years[(len(years)-1)//2], years[-1]]
    targets = []
    for year in selected:
        r = next(r for r in summary if int(r['year']) == year)
        daily = ROOT / r['daily_csv_path']
        d = rows(daily)
        assert len(d) == int(r['episode_length'])
        checked[r['daily_csv_path']] = sha(daily)
        targets.append(dict(year=year, steps=len(d), daily_csv=r['daily_csv_path'], archived_yield_kg_ha=float(r['final_grnwt']), archived_irrigation_mm=float(r['total_irrigation']), archived_nitrogen_kg_ha=float(r['total_n']), permutation_seed_sequences=[[20261022, 81, year, repeat] for repeat in (1,2,3)]))
    write('audit.json', dict(status='passed_offline_evidence_checks', simulation_started=False, source_hashes_checked=len(checked), baseline_steps=144, post_action_mask_counts_match=True, same_state_multiple_legal=40, same_state_changed=1, trajectory_changed=2, permutation_bijective=True, supplied_vectors_match_saved_mapping=True, note='NumPy RNG mapping regeneration and runtime resource limits were not independently executed; stored mapping and resource logs audited only.'))
    write('frozen_plan.json', dict(status='awaiting_user_confirmation_no_simulation', station='SYA', model_seed=0, checkpoint=5000, model_sha256='4dd74a8486c994aa2984090e5c53c1494970c064430cb33468574028feacf23b', candidate_years=years, selection_rule='sorted years at indices 0, floor((n-1)/2), n-1; no outcome selection', targets=targets, baseline_reuse_2014='079 after hash and corrected gate verification', new_baselines=2, new_permutations=9, max_new_simulations=11, rng='numpy.random.default_rng(numpy.random.SeedSequence(sequence)).permutation(n_steps); independent generator per year/repeat; save all maps before first new simulation', process_tree_rss_limit_mb=768, per_run_timeout_seconds=180, batch_timeout_seconds=2400, serial_only=True))
    checked[Path(__file__).relative_to(ROOT).as_posix()] = sha(Path(__file__))
    write('verified_source_sha256.json', checked)
    print(json.dumps(dict(status='prepared_without_simulation', selected_years=selected, max_new_simulations=11), ensure_ascii=False))

if __name__ == '__main__':
    OUT.mkdir(exist_ok=False)
    try:
        main()
    except Exception:
        write('FAILED.json', dict(traceback=traceback.format_exc(), simulation_started=False))
        raise
