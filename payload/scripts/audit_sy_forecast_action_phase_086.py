"""Offline action-phase evidence audit. Uses saved084 states and daily outputs."""
from pathlib import Path
from datetime import datetime,timedelta
import csv,json,hashlib

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/sy_forecast_action_date_smoke_086_20261022'
OLD=ROOT/'results/sy_forecast_preflight_smoke_084_attempt2_20261022'

def main():
    target=OUT/'action_phase_offline_findings.json'
    assert not target.exists()
    rows=[];summaries=[]
    for year in [2005,2014]:
        wth=next((OLD/f'rendered_inputs/SYA/{year}').rglob('*.WTH'))
        weather={}
        for line in wth.read_text().splitlines():
            p=line.split()
            if p and p[0].isdigit():weather[datetime.strptime(p[0],'%Y%j').date()]=dict(zip(['srad','tmax','tmin','rain'],map(float,p[1:5])))
        traces=[json.loads(line) for line in (OLD/f'probe_{year}_steps.jsonl').open()]
        for r in traces:
            s=r['raw_state'];d=datetime.strptime(str(s['yrdoy']),'%Y%j').date();previous=d-timedelta(days=1)
            prev_error=max(abs(float(s[k])-weather[previous][k]) for k in ['rain','srad','tmax','tmin'])
            current_error=max(abs(float(s[k])-weather[d][k]) for k in ['rain','srad','tmax','tmin'])
            assert prev_error<1e-4
            rows.append(dict(year=year,step=r['step'],action_calendar=str(d),last_observed_weather_calendar=str(previous),max_abs_error_vs_previous_day=prev_error,max_abs_error_vs_action_day=current_error,proposed_window_first=str(d),proposed_window_last=str(d+timedelta(days=6)),old_085_window_first=str(d+timedelta(days=1))))
        summaries.append(dict(year=year,steps=len(traces),previous_weather_day_matches_all=True,max_abs_error=max(r['max_abs_error_vs_previous_day'] for r in rows if r['year']==year)))
    soil=next((OLD/'runtime_snapshot_2014').rglob('SoilWat.OUT'))
    header=None;daily={}
    for line in soil.read_text().splitlines():
        if line.startswith('@YEAR'):header=line.split();header[0]='YEAR'
        elif header:
            parts=line.split()
            if len(parts)==len(header) and parts[0]=='2014':daily[int(parts[0])*1000+int(parts[1])]=dict(zip(header,parts))
    event_rows=[]
    for r in [json.loads(line) for line in (OLD/'probe_2014_steps.jsonl').open()]:
        if r['action_info']['safe_action_amir']>0:
            date=int(r['raw_state']['yrdoy']);value=float(daily[date]['IRRC'])
            assert abs(value-float(r['post_raw_state']['totir']))<1e-4
            event_rows.append(dict(action_yrdoy=date,requested_I=r['action_info']['safe_action_amir'],SoilWat_IRRC_same_date=value,post_raw_totir=r['post_raw_state']['totir']))
    with (OUT/'action_phase_offline_evidence.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result=dict(status='offline_previous_day_weather_and_same_day_action_evidence',saved_state_count=len(rows),summaries=summaries,physical_irrigation_events=event_rows,conclusion='raw yrdoy is action day; exposed raw weather matches preceding day. Future7 relative to last observed day should include action day through action day+6, rather than085 raw yrdoy+1..+7.',new_probe='086 stopped before first requested action; constructor/reset initialized DSSAT',new_training_steps=0,smoke_evaluations=0,followup='Copy085 to a new version and fix information-date mapping; independently validate before smoke, no automatic rerun in this failed batch.')
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(saved_states=len(rows),years=summaries,irrigation_events_checked=len(event_rows),training_steps=0),ensure_ascii=False))

if __name__=='__main__':main()
