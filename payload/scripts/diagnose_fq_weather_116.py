"""Bounded reproduction; preserve the failed 115 attempt untouched."""
import os, sys, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ['FORECAST097_SITE']='FQ'
os.environ['FORECAST097_SEED']='0'
os.environ['FORECAST097_SMOKE']='1'
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'src'))
import run_four_site_forecast_115 as run
run.BATCH=ROOT/'results/fq_weather_diagnostic_116'
run.OUT=run.BATCH/'attempt'
run.OUT.mkdir(parents=True,exist_ok=False)
import forecast_engineered_observation_087_action_phase_copy as forecast
original=forecast.last_observed_weather_date
def diagnose(state,records):
    try:return original(state,records)
    except ValueError:
        from sy_forecast_calendar_driver_085 import calendar_date_from_state
        from datetime import timedelta
        action=calendar_date_from_state(state)
        evidence={'action_date':str(action),'state':state,'nearby_driver':{str(action+timedelta(days=i)):records.get(action+timedelta(days=i)) for i in range(-2,2)}}
        (run.BATCH/'mismatch.json').write_text(json.dumps(evidence,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x),indent=2))
        raise
forecast.last_observed_weather_date=diagnose
run.worker('train')
