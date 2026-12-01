"""Analyze saved probe evidence only. Never starts DSSAT or training."""
from pathlib import Path
from datetime import datetime, timedelta
import csv,json,hashlib

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/sy_forecast_preflight_smoke_084_attempt2_20261022'

def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(262144),b''):h.update(b)
    return h.hexdigest()

def main():
    final=OUT/'final_gate_result.json'
    assert not final.exists(),'Refusing to overwrite final gate evidence'
    dates=[];summaries=[];used={}
    for year in [2005,2014]:
        path=OUT/f'probe_{year}_steps.jsonl'
        rows=[json.loads(line) for line in path.open(encoding='utf-8')]
        used[path.relative_to(ROOT).as_posix()]=sha(path)
        args=next(a for a in load(OUT/'actual_env_args.json') if f'_{year}_' in a['log_saving_path'])
        wp=next(p for p in args['auxiliary_file_paths'] if p.endswith('.WTH'))
        wth=ROOT/Path(wp).relative_to('/workspace')
        used[wth.relative_to(ROOT).as_posix()]=sha(wth)
        driver={}
        for line in wth.read_text().splitlines():
            parts=line.split()
            if parts and len(parts[0])==7 and parts[0].isdigit():
                d=datetime.strptime(parts[0],'%Y%j').date()
                driver[str(d)]={k:float(v) for k,v in zip(['srad','tmax','tmin','rain'],parts[1:5])}
        observed_dates=set()
        for row in rows:
            current=datetime.strptime(str(row['raw_state']['yrdoy']),'%Y%j').date()
            derived=datetime.fromisoformat(row['derived_observation_date']).date()
            first=datetime.fromisoformat(row['window_first']).date()
            observed_dates.add(str(current))
            dates.append(dict(year=year,step=row['step'],dap=row['dap'],dssat_yrdoy=row['raw_state']['yrdoy'],dssat_calendar_date=str(current),old_derived_date=str(derived),date_error_days=(derived-current).days,old_window_first=str(first),old_window_last=row['window_last'],expected_next_calendar_date=str(current+timedelta(days=1)),next1_offset_from_dssat_days=(first-current).days))
        # Weather-source consistency over all candidate windows used in the probe.
        needed={str(datetime.fromisoformat(r['derived_observation_date']).date()+timedelta(days=i)) for r in rows for i in range(1,8)}
        clean={}
        with (ROOT/'weather_clean_qc/all_sites_weather_cleaned_qc.csv').open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                if r['station']=='SYA' and r['date'][:10] in needed:
                    clean[r['date'][:10]]={k:float(r[key]) for k,key in [('srad','SRAD'),('tmax','TMAX'),('tmin','TMIN'),('rain','RAIN')]}
        assert needed.issubset(driver) and needed.issubset(clean)
        diffs={k:max(abs(clean[d][k]-driver[d][k]) for d in needed) for k in ['srad','tmax','tmin','rain']}
        q=[d for d in dates if d['year']==year]
        summaries.append(dict(year=year,steps=len(rows),old_date_equals_raw_date=sum(r['date_error_days']==0 for r in q),date_mismatch_steps=sum(r['date_error_days']!=0 for r in q),old_next1_not_raw_date_plus1_steps=sum(r['next1_offset_from_dssat_days']!=1 for r in q),date_error_distribution={str(v):sum(r['date_error_days']==v for r in q) for v in sorted(set(r['date_error_days'] for r in q))},clean_vs_rendered_max_abs_difference=diffs))
    with (OUT/'calendar_alignment_evidence.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dates[0]));w.writeheader();w.writerows(dates)
    resources=load(OUT/'probes_resources.json')
    result=dict(status='STOPPED_DATE_AND_SOURCE_GATE_FAILED',training_started=False,new_ppo_training_steps=0,completed_probe_episodes=2,smoke_evaluations=0,baseline_2014_reproduced=load(OUT/'baseline2014_reproduction.json'),calendar_summary=summaries,peak_process_tree_rss_mib=max(r['process_tree_rss_mib'] for r in resources),probe_stage_seconds=resources[-1]['elapsed_seconds'],interpretation='Old DAP-derived forecast date does not consistently match live DSSAT yrdoy. Feature source is pre-render clean CSV rather than one-decimal driver values. Stop before PPO training; do not infer forecast value.',action_execution_phase='Not independently resolved; no assumption that raw yrdoy represents end-of-day. Calendar contradiction already sufficient to stop.',next_step='Design separate correction using live calendar and actual driver, validate action-phase timing before any smoke. Preserve old scripts/models and prior exploratory results.')
    final.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    used[Path(__file__).relative_to(ROOT).as_posix()]=sha(Path(__file__))
    (OUT/'analysis_source_sha256.json').write_text(json.dumps(used,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
