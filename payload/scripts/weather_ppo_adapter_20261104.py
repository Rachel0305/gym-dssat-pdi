"""Environment adapter copied from audited116; original sources unchanged."""
from pathlib import Path
import os,sys,json,csv,hashlib,time,signal,tempfile,shutil,subprocess,traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
def sha(p):
 return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(name,obj):
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
 t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(obj,indent=2,default=str));os.replace(t,p)
def setup(plan,spec,site,seed,out):
    global PLAN,SPEC,SITE,SEED,OUT,BATCH,STATION,BASE_DIM,TRAIN_YEARS,REQUESTED,CHECKPOINTS
    PLAN,SPEC,SITE,SEED,OUT=plan,spec,site,seed,Path(out)
    BATCH=ROOT/plan['output_root'];STATION=spec['station'];BASE_DIM=spec['base_observation_dim'];TRAIN_YEARS=spec['train_years']
    REQUESTED=plan['formal_steps'];CHECKPOINTS=[25000,50000,75000,100000];stage=f'setup_{os.getpid()}'
    for p in [ROOT,ROOT/'src']:sys.path.insert(0,str(p))
    tmp=OUT/f'temp_{stage}_{os.getpid()}';tmp.mkdir();tempfile.tempdir=str(tmp)
    from forecast_thread_guard_115 import MemoryPause
    pauser=MemoryPause(BATCH/'host_memory.json',OUT/f'pause_{stage}.json')
    pauser.write(False)
    pauser.checkpoint()
    def flush_training():
        try:training_log.flush()
        except (NameError,UnboundLocalError):pass
    import torch,numpy as np,pandas as pd
    import atexit,gc,weakref
    import sy_forecast_information_date_087 as date_check
    original_date_check=date_check.last_observed_weather_date
    def diagnostic_date(state,records):
        try:return original_date_check(state,records)
        except ValueError as error:
            from datetime import timedelta
            from sy_forecast_calendar_driver_085 import calendar_date_from_state
            d=calendar_date_from_state(state)-timedelta(days=1)
            raise ValueError(f'{error}; action={state.get("yrdoy")}; state={ {k:state.get(k) for k in ["rain","srad","tmin","tmax"]} }; driver={records.get(d)}') from error
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    from ppo_optimization_logging_104 import LoggedMaskablePPO as MaskablePPO
    from sb3_contrib.common.maskable.utils import get_action_masks
    from stable_baselines3.common.callbacks import BaseCallback
    import stable_baselines3,zipfile
    with zipfile.ZipFile(ROOT/'results/sy_forecast_action_date_smoke_087_20261022/forecast_seed0_ckpt2000.zip') as z:
        assert stable_baselines3.__version__==z.read('_stable_baselines3_version').decode().strip(),'SB3 version drift since smoke'
    dump(f'{stage}_dependencies.json',dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,stable_baselines3=stable_baselines3.__version__))
    import forecast_engineered_observation_087_action_phase_copy as forecast
    forecast.last_observed_weather_date=diagnostic_date
    if SITE=="FQ":
        from fq_weather_information_date_116 import last_observed_weather_date,expected_observed_weather
        forecast.last_observed_weather_date=last_observed_weather_date
    import run_141E1_sya_actionable_weather_encoding_smoke2k as e1
    import ppo_safe_rendering
    from sy_forecast_calendar_driver_085 import calendar_date_from_state,next_calendar_window
    # Bind only the COPY; do not patch the original forecast module.
    forecast.FORECAST_FEATURE_NAMES=list(e1.NORM_FEATURES)
    forecast.RAW_FORECAST_FEATURE_NAMES=list(e1.RAW_FEATURES)
    forecast.raw_forecast_features_for_date=e1.raw_actionable_encoding
    forecast.normalize_forecast_features=e1.normalize_actionable_encoding
    engine=forecast.engine
    engine.LOWIC_INPUT_ROOT=ROOT/SPEC.get('effective_input_root', SPEC['input_root']);engine.STATION=STATION;engine.SITES=[STATION]
    engine.BINARY_IRRIGATION_LEVELS=[0.,15.,30.,45.];engine.BINARY_NITROGEN_LEVELS=[0.,40.,80.,120.]
    engine.base03222.SITE_NAMES[STATION]=SITE;ppo_safe_rendering.MULTISITE_INPUT_ROOT=engine.LOWIC_INPUT_ROOT
    engine.patch_base_module(OUT,OUT/'runtime_record.md',REQUESTED,CHECKPOINTS)
    runtime=engine.load_config();runtime['paths']['output_root']=OUT.relative_to(ROOT).as_posix();runtime['seed']=SEED;runtime['runtime']['smoke_station']=STATION
    split=engine.base03222.load_split();assert set(TRAIN_YEARS).issubset(set(split['year'].astype(int))), 'Requested year not in project environment inventory';selection=engine.base03222.build_selection(split)
    ec=forecast.direct_ppo.build_env_config(runtime,selection)
    cfg=json.loads((ROOT/'configs/143E2_sya_originIC_dual_branch_weather_reader_5k.json').read_text())
    cfg['station_code']=STATION;cfg['site']=SITE;cfg['input_profile']=SPEC['input_profile']
    original_make=engine.base03222.base.make_env
    dump(f'{stage}_runtime.json',runtime);dump(f'{stage}_env_config.json',ec)
    prior=json.loads((ROOT/'results/sy_forecast_action_date_smoke_087_20261022/smoke_runtime.json').read_text())
    for section in ['reward','action_safety','discrete_actions']:
        assert runtime[section]==prior[section],f'Contract drift:{section}'
    runtime['ppo'].update(PLAN['ppo'])
    kwargs={k:v for k,v in PLAN['ppo'].items() if k != 'net_arch'}
    if 'net_arch' in PLAN['ppo']:kwargs['policy_kwargs']={'net_arch':PLAN['ppo']['net_arch']}
    ppo_safe_rendering.SITE_INFO[STATION]['template']=Path(SPEC['source_mzx']).name
    assert sha(ROOT/SPEC['source_mzx'])==SPEC['source_mzx_sha256']
    dump(f'{stage}_site_contract.json',dict(site=SITE,station=STATION,input_root=str(engine.LOWIC_INPUT_ROOT.relative_to(ROOT)),train_years=TRAIN_YEARS,validation_years=list(range(2014,2024)),effective_ppo=kwargs,appended_weather_features=e1.NORM_FEATURES))
    captured=[];oldargs=forecast.direct_ppo.build_env_args
    def capture(*a,**kw):
        result=oldargs(*a,**kw);captured.append(result);dump(f'{stage}_env_args.json',captured);return result
    forecast.direct_ppo.build_env_args=capture
    class ReleasingForecastWrapper(forecast.EngineeredForecastObservationWrapper):
        def close(self):
            raw=self.unwrapped
            result=super().close()
            if raw.closed:
                atexit.unregister(raw._cleanup_process)
            return result
    def make(year,tag,evaluation):
        base=original_make(runtime,ec,STATION,year,SEED,tag,evaluation=evaluation)
        try:
            enhanced=ReleasingForecastWrapper(base,runtime,ec,cfg,STATION,year)
            assert enhanced.base_observation_dim==BASE_DIM
            return enhanced
        except Exception:base.close();raise
    def chain(env):
        result=[]
        while True:
            result.append(type(env).__module__+'.'+type(env).__name__)
            if 'env' not in vars(env):return result
            env=vars(env)['env']
    def check_observation(env,obs):
        pauser.checkpoint(flush_training)
        assert np.asarray(obs).shape==(BASE_DIM+12,) and np.isfinite(obs).all()
        state=env.unwrapped._state;date=calendar_date_from_state(state)
        observed_date=date-pd.Timedelta(days=1)
        assert pd.Timestamp(observed_date)==env.last_observation_date
        window=next_calendar_window({'yrdoy':int(observed_date.strftime('%Y%j'))},env.actual_driver_records)
        assert window[0][0]==date and window[-1][0]==date+pd.Timedelta(days=6)
        actual=env.actual_driver_records[observed_date]
        if SITE=="FQ":actual=expected_observed_weather(actual)
        # Raw weather is previous-day information; yrDOY is the pending action day.
        for k in ['rain','tmin','tmax','srad']:
            assert abs(float(state[k])-actual[k])<=1e-4,(date,k,state[k],actual[k])
        r=np.array([v['rain'] for d,v in window]);tx=np.array([v['tmax'] for d,v in window]);tn=np.array([v['tmin'] for d,v in window]);sr=np.array([v['srad'] for d,v in window]);wet=np.flatnonzero(r>=1)
        raw=dict(rain_next1_mm=float(r[0]),rain_next3_mm=float(sum(r[:3])),rain_next7_mm=float(sum(r)),rain_max_next7_mm=float(max(r)),rain_days_next7=float(sum(r>=1)),first_rain_lead_days=float(wet[0]+1 if len(wet) else 7),tmax_mean_next7_c=float(tx.mean()),tmax_max_next7_c=float(tx.max()),tmin_mean_next7_c=float(tn.mean()),srad_mean_next7_mj_m2=float(sr.mean()),valid_days_next7=7.,dry_spell_next7_flag=float(sum(r)<=5))
        assert all(abs(raw[k]-env.last_raw_forecast_features[k])<=1e-6 for k in raw)
        norm=e1.normalize_actionable_encoding(raw,cfg['forecast_features']['scales'])
        assert np.allclose(obs[BASE_DIM:],[norm[k] for k in e1.NORM_FEATURES],atol=1e-5,rtol=0)
        return date
    return locals()
