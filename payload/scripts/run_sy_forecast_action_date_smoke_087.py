"""One date probe, then gated2K forecast smoke. No formal-training interface."""
from pathlib import Path
import os,sys,json,csv,hashlib,time,signal,tempfile,shutil,subprocess,traceback

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/sy_forecast_action_date_smoke_087_20261022'

def dump(name,obj):
    p=OUT/name;p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)),encoding='utf-8')

def sha(p):
    p=Path(p).resolve();assert p.is_relative_to(ROOT)
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(262144),b''):h.update(b)
    return h.hexdigest()

def watch(stage,limit,seconds):
    import psutil
    assert psutil.virtual_memory().available>=4*1024**3,'Less than4GiB available RAM'
    samples=[];start=time.monotonic()
    with (OUT/f'{stage}.log').open('w') as log:
        p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker',stage],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while p.poll() is None:
                try:tree=[psutil.Process(p.pid),*psutil.Process(p.pid).children(recursive=True)]
                except psutil.Error:tree=[]
                rss=0
                for q in tree:
                    try:rss+=q.memory_info().rss
                    except psutil.Error:pass
                elapsed=time.monotonic()-start;samples.append(dict(seconds=elapsed,rss_tree_mib=rss/1024**2))
                if rss>limit*1024**2 or elapsed>seconds:raise RuntimeError(f'{stage}: resource limit')
                if len(samples)%30==0 and sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())>2*1024**3:raise RuntimeError('Output limit2GiB')
                time.sleep(1)
            assert p.returncode==0,f'{stage} failed; inspect log'
        finally:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=5)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
            dump(f'{stage}_resources.json',samples)

def worker(stage):
    for p in [ROOT,ROOT/'src']:sys.path.insert(0,str(p))
    tmp=OUT/f'temp_{stage}';tmp.mkdir();tempfile.tempdir=str(tmp)
    import torch,numpy as np,pandas as pd
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.maskable.utils import get_action_masks
    from stable_baselines3.common.callbacks import BaseCallback
    import forecast_engineered_observation_087_action_phase_copy as forecast
    import run_141E1_sya_actionable_weather_encoding_smoke2k as e1
    import ppo_safe_rendering
    from sy_forecast_calendar_driver_085 import calendar_date_from_state,next_calendar_window
    # Bind only the COPY; do not patch the original forecast module.
    forecast.FORECAST_FEATURE_NAMES=list(e1.NORM_FEATURES)
    forecast.RAW_FORECAST_FEATURE_NAMES=list(e1.RAW_FEATURES)
    forecast.raw_forecast_features_for_date=e1.raw_actionable_encoding
    forecast.normalize_forecast_features=e1.normalize_actionable_encoding
    engine=forecast.engine
    engine.LOWIC_INPUT_ROOT=forecast.INPUT_PROFILES['originIC'];engine.STATION='SYA';engine.SITES=['SYA']
    engine.BINARY_IRRIGATION_LEVELS=[0.,15.,30.,45.];engine.BINARY_NITROGEN_LEVELS=[0.,40.,80.,120.]
    engine.base03222.SITE_NAMES['SYA']='SY';ppo_safe_rendering.MULTISITE_INPUT_ROOT=engine.LOWIC_INPUT_ROOT
    engine.patch_base_module(OUT,OUT/'runtime_record.md',2000,[1000,2000])
    runtime=engine.load_config();runtime['paths']['output_root']=OUT.relative_to(ROOT).as_posix()
    selection=engine.base03222.build_selection(engine.base03222.load_split())
    ec=forecast.direct_ppo.build_env_config(runtime,selection)
    cfg=json.loads((ROOT/'configs/143E2_sya_originIC_dual_branch_weather_reader_5k.json').read_text())
    original_make=engine.base03222.base.make_env
    dump(f'{stage}_runtime.json',runtime);dump(f'{stage}_env_config.json',ec)
    captured=[];oldargs=forecast.direct_ppo.build_env_args
    def capture(*a,**kw):
        result=oldargs(*a,**kw);captured.append(result);dump(f'{stage}_env_args.json',captured);return result
    forecast.direct_ppo.build_env_args=capture
    def make(year,tag,evaluation):
        base=original_make(runtime,ec,'SYA',year,0,tag,evaluation=evaluation)
        try:return forecast.EngineeredForecastObservationWrapper(base,runtime,ec,cfg,'SYA',year)
        except Exception:base.close();raise
    def chain(env):
        result=[]
        while True:
            result.append(type(env).__module__+'.'+type(env).__name__)
            if 'env' not in vars(env):return result
            env=vars(env)['env']
    def check_observation(env,obs):
        assert np.asarray(obs).shape==(37,) and np.isfinite(obs).all()
        state=env.unwrapped._state;date=calendar_date_from_state(state)
        observed_date=date-pd.Timedelta(days=1)
        assert pd.Timestamp(observed_date)==env.last_observation_date
        window=next_calendar_window({'yrdoy':int(observed_date.strftime('%Y%j'))},env.actual_driver_records)
        assert window[0][0]==date and window[-1][0]==date+pd.Timedelta(days=6)
        actual=env.actual_driver_records[observed_date]
        # Raw weather is previous-day information; yrDOY is the pending action day.
        for k in ['rain','tmin','tmax','srad']:
            assert abs(float(state[k])-actual[k])<=1e-4,(date,k,state[k],actual[k])
        r=np.array([v['rain'] for d,v in window]);tx=np.array([v['tmax'] for d,v in window]);tn=np.array([v['tmin'] for d,v in window]);sr=np.array([v['srad'] for d,v in window]);wet=np.flatnonzero(r>=1)
        raw=dict(rain_next1_mm=float(r[0]),rain_next3_mm=float(sum(r[:3])),rain_next7_mm=float(sum(r)),rain_max_next7_mm=float(max(r)),rain_days_next7=float(sum(r>=1)),first_rain_lead_days=float(wet[0]+1 if len(wet) else 7),tmax_mean_next7_c=float(tx.mean()),tmax_max_next7_c=float(tx.max()),tmin_mean_next7_c=float(tn.mean()),srad_mean_next7_mj_m2=float(sr.mean()),valid_days_next7=7.,dry_spell_next7_flag=float(sum(r)<=5))
        assert all(abs(raw[k]-env.last_raw_forecast_features[k])<=1e-6 for k in raw)
        norm=e1.normalize_actionable_encoding(raw,cfg['forecast_features']['scales'])
        assert np.allclose(obs[25:],[norm[k] for k in e1.NORM_FEATURES],atol=1e-5,rtol=0)
        return date
    def rollout(year,tag,model=None,pulse=False):
        signal.alarm(180);env=None
        try:
            env=make(year,tag,True);dump(f'{tag}_wrapper_chain.json',chain(env))
            assert 'LateIrrigationReserveMaskWrapper' in chain(env)[1]
            obs,info=env.reset();rows=[];saved_obs=[];total_i=total_n=0.
            with (OUT/f'{tag}_steps.jsonl').open('w') as log:
                for step in range(260):
                    date=check_observation(env,obs);mask=np.asarray(get_action_masks(env),dtype=bool)
                    assert mask.shape==(16,) and mask.any()
                    state=dict(env.unwrapped._state)
                    action=5 if pulse and step==0 else 0 if pulse else int(model.predict(obs,action_masks=mask,deterministic=True)[0])
                    assert mask[action]
                    current_obs=obs.copy();pre_forecast=dict(env.last_raw_forecast_features)
                    nxt,reward,term,trunc,info=env.step(action)
                    ai=dict(env.last_action_info);post=dict(env.unwrapped._state)
                    postdate=calendar_date_from_state(post)
                    if not term:assert (postdate-date).days==1
                    i=float(ai['safe_action_amir']);n=float(ai['safe_action_anfer']);total_i+=i;total_n+=n
                    assert abs(float(post['totir'])-total_i)<1e-4
                    assert abs(float(post['cumsumfert'])-total_n)<1e-4
                    row=dict(step=step,yrdoy=state['yrdoy'],date=str(date),last_observed_weather_date=str(date-pd.Timedelta(days=1)),post_yrdoy=post['yrdoy'],window_first=str(date),window_last=str(date+pd.Timedelta(days=6)),action=action,I=i,N=n,total_I=total_i,total_N=total_n,pre_totir=state['totir'],post_totir=post['totir'],pre_raw_weather={k:state[k] for k in ['rain','tmax','tmin','srad']},reward=float(reward),terminated=bool(term),truncated=bool(trunc),obs=current_obs.tolist(),mask=mask.tolist(),pre_action_raw_forecast=pre_forecast,post_action_raw_forecast=dict(env.last_raw_forecast_features))
                    # Forecast wrapper has now advanced; keep pre-action features explicitly.
                    row['supplied_forecast']=current_obs[25:].tolist()
                    log.write(json.dumps(row,default=lambda v:v.item() if hasattr(v,'item') else str(v))+'\n');log.flush();rows.append(row)
                    if len(saved_obs)<4:saved_obs.append((current_obs,mask.copy(),action))
                    obs=nxt
                    if term or trunc:break
                assert term and not trunc
            snapshot=OUT/f'{tag}_snapshot';snapshot.mkdir()
            rawtmp=Path(env.unwrapped._tmp_folder).resolve();assert rawtmp.is_relative_to(OUT)
            shutil.copytree(rawtmp,snapshot/'dssat')
            latest=forecast.direct_ppo.latest_observation_dict(env.env,obs[:25],info)
            result=dict(year=year,steps=len(rows),yield_kg_ha=forecast.direct_ppo.scalar(latest.get('grnwt',float('nan'))),I=total_i,N=total_n,PFP_N=None if total_n==0 else forecast.direct_ppo.scalar(latest.get('grnwt',float('nan')))/total_n,normal_termination=True)
            dump(f'{tag}_result.json',result)
            return rows,result,saved_obs
        finally:
            signal.alarm(0)
            if env is not None:env.close()
    if stage=='date_probe':
        rows,result,_=rollout(2014,'date_probe2014',pulse=True)
        path=OUT/'date_probe2014_snapshot/dssat/SoilWat.OUT'
        daily={};header=None
        for line in path.read_text().splitlines():
            if line.startswith('@YEAR'):header=line.split();header[0]='YEAR'
            elif header and line.strip() and line.split()[0]=='2014':
                vals=line.split()
                if len(vals)==len(header):daily[int(vals[0])*1000+int(vals[1])]=dict(zip(header,vals))
        first=int(rows[0]['yrdoy'])
        assert float(daily[first]['IRRC'])==15.,'SoilWat does not locate irrigation on action-state date'
        assert all(abs(float(daily[int(r['yrdoy'])]['IRRC'])-r['total_I'])<=1e-4 for r in rows if int(r['yrdoy']) in daily)
        evidence=[dict(date=r['date'],action=r['action'],I=r['I'],driver_date=r['yrdoy'],DSSAT_daily_IRRC=float(daily[int(r['yrdoy'])]['IRRC']),post_totir=r['post_totir'],window_first=r['window_first'],window_last=r['window_last']) for r in rows if int(r['yrdoy']) in daily]
        pd.DataFrame(evidence).to_csv(OUT/'action_date_evidence.csv',index=False)
        dump('date_gate.json',dict(status='passed',steps_checked=len(rows),action_applied_on='pre-action raw yrdoy calendar date D',current_weather='raw weather matches D-1; action day weather is not in the base observation',forecast_window='D..D+6, immediately following last observed weather date',pulse_I=15,pulse_N=40,independent_physical_output=str(path.relative_to(ROOT)),snapshot_weather_sha256=sha(OUT/'date_probe2014_snapshot/dssat/CNSY1401.WTH')))
        return
    assert stage=='smoke' and json.loads((OUT/'date_gate.json').read_text())['status']=='passed'
    class SingleActiveRandomYear(engine.base03222.RandomYearEnv):
        def _env_for(self,year):
            year=int(year)
            for oldyear in list(self.envs):
                if oldyear!=year:self.envs.pop(oldyear).close()
            if year not in self.envs:self.envs[year]=make(year,f'087_train_{year}',False)
            return self.envs[year]
        def step(self,action):
            date=check_observation(self.current_env,self.current_env.last_raw_enhanced_obs)
            obs,reward,term,trunc,info=super().step(action)
            assert np.isfinite(obs).all() and np.isfinite(reward)
            return obs,reward,term,trunc,info
    env=None
    class SaveCallback(BaseCallback):
        def _on_step(self):
            assert self.model.num_timesteps<=2016
            if self.model.num_timesteps in [1000,2000]:
                self.model.save(str(OUT/f'forecast_seed0_ckpt{self.model.num_timesteps}.zip'))
                dump(f'checkpoint_{self.model.num_timesteps}_metadata.json',dict(num_timesteps=self.model.num_timesteps,n_updates=self.model._n_updates))
            if self.model.num_timesteps%144==0:
                dump('training_progress.json',dict(num_timesteps=self.model.num_timesteps,n_updates=self.model._n_updates,episodes=len(env.switch_log)))
            return True
    try:
        env=SingleActiveRandomYear(runtime,ec,'SYA',list(range(2005,2014)),0)
        model=MaskablePPO('MlpPolicy',env,verbose=0,seed=0,device='cpu',**engine.base03222.base.ppo_kwargs(runtime))
        assert model.observation_space.shape==(37,)
        dump('smoke_policy.json',dict(policy=str(model.policy),parameters=sum(p.numel() for p in model.policy.parameters()),hidden_layers=[64,64],weather_encoding=e1.NORM_FEATURES))
        model.learn(total_timesteps=2000,reset_num_timesteps=True,callback=SaveCallback())
        assert model.num_timesteps==2016
        model.save(str(OUT/'forecast_seed0_final2016.zip'))
        pd.DataFrame(env.switch_log).to_csv(OUT/'training_year_switch_log.csv',index=False)
        pd.DataFrame([dict(year=y,episodes=env.reset_counts[y]) for y in env.years]).to_csv(OUT/'training_year_counts.csv',index=False)
        old=pd.read_csv(ROOT/'benchmark_results/046_10_sya_originIC_expanded_action_maskableppo/logs/032_22_SYA_training_year_switch_log.csv')
        observed=[r['year'] for r in env.switch_log]
        assert observed==old.year.astype(int).tolist()[:len(observed)],'Year sampling prefix changed'
    finally:
        if env is not None:env.close()
    checkpoint=MaskablePPO.load(str(OUT/'forecast_seed0_ckpt2000.zip'),device='cpu')
    assert checkpoint.num_timesteps==2000 and checkpoint._n_updates==65
    reloaded=MaskablePPO.load(str(OUT/'forecast_seed0_ckpt2000.zip'),device='cpu')
    assert all(torch.equal(v,reloaded.policy.state_dict()[k]) for k,v in checkpoint.policy.state_dict().items())
    results=[]
    for year in [2014,2018,2023]:
        _,result,examples=rollout(year,f'smoke_eval{year}',model=checkpoint)
        for obs,mask,action in examples:assert int(reloaded.predict(obs,action_masks=mask,deterministic=True)[0])==action
        results.append(result);dump('smoke_evaluation_results.json',results)
    dump('smoke_gate.json',dict(status='passed_technical_only',requested_training_steps=2000,actual_final_steps=2016,evaluated_model_steps=2000,saved_model_n_updates=checkpoint._n_updates,eval_years=[2014,2018,2023],year_sampling_prefix_matches_baseline=True,save_load_actions_and_weights_equal=True,performance_gate_used=False,no_formal_training=True))

def main():
    if '--worker' in sys.argv:
        try:worker(sys.argv[-1])
        except Exception:
            dump(f'FAILED_{sys.argv[-1]}.json',dict(traceback=traceback.format_exc()));raise
        return
    OUT.mkdir(exist_ok=False)
    protected=[ROOT/'src/forecast_engineered_observation_056_057.py',ROOT/'src/forecast_engineered_observation_085_calendar_copy.py',ROOT/'src/forecast_engineered_observation_087_action_phase_copy.py',ROOT/'src/sy_forecast_information_date_087.py',ROOT/'src/sy_forecast_calendar_driver_085.py',ROOT/'src/run_141E1_sya_actionable_weather_encoding_smoke2k.py',ROOT/'src/run_sya_lowIC_binary_timing_maskableppo_042_10.py',ROOT/'sb3_wrapper.py',ROOT/'scripts/run_sy_forecast_action_date_smoke_086.py',ROOT/'DSSAT_auto_validation/multisite_new_cultivar_inputs_013/SY/MZCER048.CUL',ROOT/'DSSAT_auto_validation/multisite_new_cultivar_inputs_013/SY/SOIL.SOL',ROOT/'DSSAT_auto_validation/multisite_new_cultivar_inputs_013/SY/CNSY1201.MZX',ROOT/'weather_clean_qc/all_sites_weather_cleaned_qc.csv',ROOT/'benchmark_results/046_10_sya_originIC_expanded_action_maskableppo/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt100000.zip']
    before={str(p.relative_to(ROOT)):sha(p) for p in protected};dump('protected_sha256_before.json',before)
    dump('execution_prompt_sha256.json',dict(prompt=sha(ROOT/'prompts/2026-10-22_087_sy_forecast_corrected_date_and_smoke.md'),runner=sha(Path(__file__))))
    try:
        watch('date_probe',768,210)
        watch('smoke',1024,1500)
        dump('result.json',dict(status='completed_date_gate_and_2k_technical_smoke',formal_training=False))
    except Exception:
        dump('FAILED.json',dict(traceback=traceback.format_exc(),formal_training=False));raise
    finally:
        after={str(p.relative_to(ROOT)):sha(p) for p in protected};dump('protected_sha256_after.json',after)
        dump('protected_files_check.json',dict(unchanged=before==after))

if __name__=='__main__':main()
