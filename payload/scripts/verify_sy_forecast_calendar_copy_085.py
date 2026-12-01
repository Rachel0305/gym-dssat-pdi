"""Verify copied calendar logic using084 saved states. No simulation/import of PPO."""
from pathlib import Path
from datetime import timedelta
import sys,json,csv,hashlib,ast,traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.dont_write_bytecode=True
from sy_forecast_calendar_driver_085 import calendar_date_from_state,read_actual_wth,next_calendar_window

OUT=ROOT/'results/sy_forecast_calendar_copy_085_20261022'
EVIDENCE=ROOT/'results/sy_forecast_preflight_smoke_084_attempt2_20261022'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(name,obj):(OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    original=ROOT/'src/forecast_engineered_observation_056_057.py'
    backup=ROOT/'backups/085_forecast_calendar/forecast_engineered_observation_056_057.py'
    copied=ROOT/'src/forecast_engineered_observation_085_calendar_copy.py'
    expected='97f193cb42ba044a3e09cfC0dcbda1a455c4d5ad214cf60339a2a2d48e0b90f8'.lower()
    assert sha(original)==sha(backup)==expected
    for p in [copied,ROOT/'src/sy_forecast_calendar_driver_085.py']:
        ast.parse(p.read_text(encoding='utf-8'))
    args=json.loads((EVIDENCE/'actual_env_args.json').read_text())
    evidence=[];hashes={}
    for year in [2005,2014]:
        arg=next(a for a in args if f'_{year}_' in a['log_saving_path'])
        wth=ROOT/next(p for p in arg['auxiliary_file_paths'] if p.endswith('.WTH')).removeprefix('/workspace/')
        records=read_actual_wth(wth);hashes[wth.relative_to(ROOT).as_posix()]=sha(wth)
        for line in (EVIDENCE/f'probe_{year}_steps.jsonl').open(encoding='utf-8'):
            row=json.loads(line);state=row['raw_state']
            date=calendar_date_from_state(state);window=next_calendar_window(state,records)
            assert window[0][0]==date+timedelta(days=1)
            assert window[-1][0]==date+timedelta(days=7)
            evidence.append(dict(year=year,step=row['step'],dap=row['dap'],raw_yrdoy=state['yrdoy'],corrected_calendar_date=str(date),old_derived_date=row['derived_observation_date'],first=str(window[0][0]),last=str(window[-1][0]),driver_rain_next1=window[0][1]['rain'],driver_rain_next3=sum(v['rain'] for d,v in window[:3]),driver_rain_next7=sum(v['rain'] for d,v in window)))
        assert sha(wth)==hashes[wth.relative_to(ROOT).as_posix()]
    # Meaningful edge cases: invalid dates/missing raw calendar cannot fall back toDAP.
    for state in [{'dap':1},{'yrdoy':2023366},{'yrdoy':2023000}]:
        try:calendar_date_from_state(state)
        except (ValueError,TypeError):pass
        else:raise AssertionError(f'Invalid state accepted:{state}')
    assert str(calendar_date_from_state({'yrdoy':2024366}))=='2024-12-31'
    artificial=read_actual_wth(ROOT/'results/sy_forecast_preflight_smoke_084_attempt2_20261022/rendered_inputs/SYA/2014/084_probe_2014/CNSY1401.WTH')
    anchor=max((d for d in artificial if d.month in [5,6,7,8]),key=lambda d:(artificial[d]['rain'],-d.toordinal()))
    assert next_calendar_window({'yrdoy':int((anchor-timedelta(days=1)).strftime('%Y%j'))},artificial)[0][1]['rain']==artificial[anchor]['rain']
    with (OUT/'corrected_calendar_windows.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(evidence[0]));w.writeheader();w.writerows(evidence)
    for p in [original,backup,copied,ROOT/'src/sy_forecast_calendar_driver_085.py',Path(__file__)]:hashes[p.relative_to(ROOT).as_posix()]=sha(p)
    dump('source_sha256.json',hashes)
    dump('verification.json',dict(status='passed_offline_copy_calendar_and_driver_checks',saved_states_checked=len(evidence),original_unchanged=True,backup_identical_to_original=True,original_weather_unchanged=True,new_simulations=0,new_training_steps=0,large_rain_anchor=dict(date=str(anchor),rain=artificial[anchor]['rain']),remaining_gate='Determine whether live yrdoy weather is already observed or pending action; no claim runtime action-phase alignment passed',implementation_scope='Copied generic observation wrapper calendar and driver corrections only; new37D single-branch runner not yet implemented'))
    print('Passed284 saved-state calendar/driver checks. Original script and WTH hashes unchanged. No simulation/training.')

if __name__=='__main__':
    OUT.mkdir(exist_ok=False)
    try:main()
    except Exception:
        dump('FAILED.json',dict(traceback=traceback.format_exc(),simulation_started=False));raise
