"""Bounded SY seed0 forecast100K, copied from passed087. No seed expansion."""
from pathlib import Path
import os,sys,json,csv,hashlib,time,signal,tempfile,shutil,subprocess,traceback

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/sy_forecast_seed0_100k_091_20261022'
STARTED=time.monotonic()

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
                if time.monotonic()-STARTED>8*3600:raise RuntimeError('Whole batch8-hour limit')
                if len(samples)%10==0:dump('live_resource.json',dict(stage=stage,seconds=elapsed,rss_tree_mib=rss/1024**2,pid=p.pid))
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
    import atexit,gc,weakref
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.maskable.utils import get_action_masks
    from stable_baselines3.common.callbacks import BaseCallback
    import stable_baselines3,zipfile
    with zipfile.ZipFile(ROOT/'results/sy_forecast_action_date_smoke_087_20261022/forecast_seed0_ckpt2000.zip') as z:
        assert stable_baselines3.__version__==z.read('_stable_baselines3_version').decode().strip(),'SB3 version drift since smoke'
    dump(f'{stage}_dependencies.json',dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,stable_baselines3=stable_baselines3.__version__))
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
    engine.patch_base_module(OUT,OUT/'runtime_record.md',100000,[25000,50000,75000,100000])
    runtime=engine.load_config();runtime['paths']['output_root']=OUT.relative_to(ROOT).as_posix()
    selection=engine.base03222.build_selection(engine.base03222.load_split())
    ec=forecast.direct_ppo.build_env_config(runtime,selection)
    cfg=json.loads((ROOT/'configs/143E2_sya_originIC_dual_branch_weather_reader_5k.json').read_text())
    original_make=engine.base03222.base.make_env
    dump(f'{stage}_runtime.json',runtime);dump(f'{stage}_env_config.json',ec)
    prior=json.loads((ROOT/'results/sy_forecast_action_date_smoke_087_20261022/smoke_runtime.json').read_text())
    for section in ['ppo','reward','action_safety','discrete_actions']:
        assert runtime[section]==prior[section],f'Contract drift:{section}'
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
        base=original_make(runtime,ec,'SYA',year,0,tag,evaluation=evaluation)
        try:return ReleasingForecastWrapper(base,runtime,ec,cfg,'SYA',year)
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
                    row=dict(step=step,yrdoy=state['yrdoy'],date=str(date),last_observed_weather_date=str(date-pd.Timedelta(days=1)),post_yrdoy=post['yrdoy'],window_first=str(date),window_last=str(date+pd.Timedelta(days=6)),action=action,I=i,N=n,total_I=total_i,total_N=total_n,pre_totir=state['totir'],post_totir=post['totir'],pre_raw_weather={k:state[k] for k in ['rain','tmax','tmin','srad']},reward=float(reward),terminated=bool(term),truncated=bool(trunc),obs=current_obs.tolist(),mask=mask.tolist(),pre_action_raw_forecast=pre_forecast,post_action_raw_forecast=dict(env.last_raw_forecast_features),post_mask_count=int(ai['mask_valid_action_count']))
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
    if stage=='memory_probe':
        import psutil
        refs=[]; evidence=[]
        for cycle in range(18):
            signal.alarm(180)
            env=make(2005+cycle%9,f'probe_{cycle}',False)
            obs,info=env.reset()
            for j in range(8):
                check_observation(env,obs)
                obs,rew,term,trunc,info=env.step(0)
                assert not term and not trunc
            refs.append(weakref.ref(env.unwrapped))
            env.close();del env;gc.collect()
            alive=sum(r() is not None for r in refs)
            evidence.append(dict(cycle=cycle,alive_closed_instances=alive,rss_mib=psutil.Process().memory_info().rss/1024**2))
            dump('memory_probe_progress.json',evidence)
            assert alive==0,'Closed DSSAT instance retained'
        signal.alarm(0)
        growth=evidence[-1]['rss_mib']-evidence[8]['rss_mib']
        assert growth<32,('RSS growth after warmup',growth)
        dump('memory_gate.json',dict(status='passed',cycles=18,steps=144,all_closed_instances_released=True,growth_after_warmup_mib=growth))
        return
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
    if stage=='compat_2000_2014':
        source=ROOT/'results/sy_forecast_action_date_smoke_087_20261022'
        model=MaskablePPO.load(str(source/'forecast_seed0_ckpt2000.zip'),device='cpu')
        rows,result,_=rollout(2014,stage,model=model)
        old=[json.loads(line) for line in (source/'smoke_eval2014_steps.jsonl').open()]
        assert len(rows)==len(old)==144
        for r,b in zip(rows,old):
            assert r['action']==b['action'] and r['I']==b['I'] and r['N']==b['N']
            assert r['mask']==b['mask'] and np.allclose(r['obs'],b['obs'],atol=1e-6,rtol=0)
        expected=json.loads((source/'smoke_eval2014_result.json').read_text())
        assert abs(result['yield_kg_ha']-expected['yield_kg_ha'])<=.5
        assert result['I']==expected['I'] and result['N']==expected['N']
        dump('upgrade_compatibility_gate.json',dict(status='passed',steps=144,actions_inputs_masks_and_doses_equal=True,yield_matches=True,training_started=False))
        return
    if stage.startswith('eval_'):
        _,step,year=stage.split('_');step=int(step);year=int(year)
        assert step in [25000,50000,75000,100000] and year in range(2014,2024)
        path=OUT/f'forecast_seed0_ckpt{step}.zip'
        model=MaskablePPO.load(str(path),device='cpu')
        assert model.num_timesteps==step and model._n_updates==((step-1)//144)*5
        reloaded=MaskablePPO.load(str(path),device='cpu')
        assert all(torch.equal(v,reloaded.policy.state_dict()[k]) for k,v in model.policy.state_dict().items())
        rows,result,examples=rollout(year,stage,model=model)
        for obs,mask,action in examples:assert int(reloaded.predict(obs,action_masks=mask,deterministic=True)[0])==action
        result.update(checkpoint_step=step,model_sha256=sha(path),irrigation_event_count=sum(r['I']>0 for r in rows),nitrogen_event_count=sum(r['N']>0 for r in rows),reward_sum=sum(r['reward'] for r in rows),steps_file=f'{stage}_steps.jsonl')
        dump(f'{stage}_summary.json',result)
        return
    assert stage=='train'
    training_log=(OUT/'training_steps.csv').open('w',newline='')
    training_writer=csv.writer(training_log)
    training_writer.writerow(['step','year','yrdoy','action','legal_count','I','N','reward','terminated','truncated']+[f'obs_{k}' for k in range(37)])
    counter=[0]
    class SingleActiveRandomYear(engine.base03222.RandomYearEnv):
        def _env_for(self,year):
            year=int(year)
            for oldyear in list(self.envs):
                if oldyear!=year:self.envs.pop(oldyear).close();gc.collect()
            if year not in self.envs:self.envs[year]=make(year,f'091_train_{year}',False)
            return self.envs[year]
        def reset(self,*args,**kwargs):
            signal.alarm(180)
            return super().reset(*args,**kwargs)
        def step(self,action):
            date=check_observation(self.current_env,self.current_env.last_raw_enhanced_obs)
            vector=self.current_env.last_raw_enhanced_obs.copy()
            mask=np.asarray(self.current_env.action_masks(),dtype=bool)
            requested=int(np.asarray(action).item());assert mask[requested]
            obs,reward,term,trunc,info=super().step(action)
            assert np.isfinite(obs).all() and np.isfinite(reward)
            ai=self.current_env.last_action_info;counter[0]+=1
            training_writer.writerow([counter[0],self.current_year,int(date.strftime('%Y%j')),requested,int(mask.sum()),ai['safe_action_amir'],ai['safe_action_anfer'],float(reward),bool(term),bool(trunc),*vector.tolist()])
            if counter[0]%24==0:training_log.flush()
            if term or trunc:signal.alarm(0)
            return obs,reward,term,trunc,info
    env=None
    class SaveCallback(BaseCallback):
        def _on_step(self):
            assert self.model.num_timesteps<=100080
            if self.model.num_timesteps in [25000,50000,75000,100000]:
                self.model.save(str(OUT/f'forecast_seed0_ckpt{self.model.num_timesteps}.zip'))
                dump(f'checkpoint_{self.model.num_timesteps}_metadata.json',dict(num_timesteps=self.model.num_timesteps,n_updates=self.model._n_updates))
            if self.model.num_timesteps%144==0:
                dump('training_progress.json',dict(num_timesteps=self.model.num_timesteps,n_updates=self.model._n_updates,episodes=len(env.switch_log)))
                training_log.flush()
                pd.DataFrame(env.switch_log).to_csv(OUT/'training_year_switch_log.csv',index=False)
            return True
    try:
        env=SingleActiveRandomYear(runtime,ec,'SYA',list(range(2005,2014)),0)
        model=MaskablePPO('MlpPolicy',env,verbose=0,seed=0,device='cpu',**engine.base03222.base.ppo_kwargs(runtime))
        assert model.observation_space.shape==(37,)
        dump('formal_policy.json',dict(policy=str(model.policy),parameters=sum(p.numel() for p in model.policy.parameters()),hidden_layers=[64,64],weather_encoding=e1.NORM_FEATURES))
        dump('train_wrapper_chain.json',chain(env.current_env))
        model.learn(total_timesteps=100000,reset_num_timesteps=True,callback=SaveCallback())
        signal.alarm(0)
        assert model.num_timesteps==100080 and counter[0]==100080
        model.save(str(OUT/'forecast_seed0_final100080.zip'))
        pd.DataFrame(env.switch_log).to_csv(OUT/'training_year_switch_log.csv',index=False)
        pd.DataFrame([dict(year=y,episodes=env.reset_counts[y]) for y in env.years]).to_csv(OUT/'training_year_counts.csv',index=False)
        old=pd.read_csv(ROOT/'benchmark_results/046_10_sya_originIC_expanded_action_maskableppo/logs/032_22_SYA_training_year_switch_log.csv')
        observed=[r['year'] for r in env.switch_log]
        archived_years=old.year.astype(int).tolist()
        overlap=min(len(observed),len(archived_years))
        assert observed[:overlap]==archived_years[:overlap],'Year sampling prefix changed'
        expected_years=np.random.default_rng(0).choice(list(range(2005,2014)),size=len(observed)).tolist()
        assert observed==expected_years,'Independent year RNG sequence changed'
    finally:
        signal.alarm(0);training_log.close()
        if env is not None:env.close()
    dump('training_finished.json',dict(requested_steps=100000,actual_final_steps=100080,main_checkpoint_steps=100000,main_checkpoint_updates=3470,year_sampling_prefix_matches_baseline=True))

def compare_results(completed):
    import statistics
    base=ROOT/'benchmark_results/046_10_sya_originIC_expanded_action_maskableppo/evaluation/046_10_checkpoint_validation_summary.csv'
    with base.open(encoding='utf-8-sig',newline='') as f:old=list(csv.DictReader(f))
    pairs=[]
    for r in completed:
        matches=[b for b in old if int(b['checkpoint_step'])==r['checkpoint_step'] and int(b['year'])==r['year'] and int(b['seed'])==0]
        assert len(matches)==1
        b=matches[0];by=float(b['final_grnwt']);bi=float(b['total_irrigation']);bn=float(b['total_n'])
        pairs.append(dict(checkpoint=r['checkpoint_step'],year=r['year'],forecast_yield=r['yield_kg_ha'],baseline_yield=by,delta_yield=r['yield_kg_ha']-by,delta_yield_percent=None if by==0 else 100*(r['yield_kg_ha']-by)/by,forecast_I=r['I'],baseline_I=bi,delta_I=r['I']-bi,forecast_N=r['N'],baseline_N=bn,delta_N=r['N']-bn,forecast_PFP_N=r['PFP_N'],baseline_PFP_N=None if bn==0 else by/bn))
    with (OUT/'paired_year_comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
    progress=[]
    for step in [25000,50000,75000,100000]:
        p=[r for r in pairs if r['checkpoint']==step];assert len(p)==10
        valid_pfp=[r['forecast_PFP_N'] for r in p if r['forecast_PFP_N'] is not None]
        progress.append(dict(checkpoint=step,mean_forecast_yield=statistics.mean(r['forecast_yield'] for r in p),mean_baseline_yield=statistics.mean(r['baseline_yield'] for r in p),mean_yield_difference=statistics.mean(r['delta_yield'] for r in p),mean_forecast_I=statistics.mean(r['forecast_I'] for r in p),mean_baseline_I=statistics.mean(r['baseline_I'] for r in p),mean_forecast_N=statistics.mean(r['forecast_N'] for r in p),mean_baseline_N=statistics.mean(r['baseline_N'] for r in p),mean_forecast_PFP_N=statistics.mean(valid_pfp) if valid_pfp else None,yield_positive_years=sum(r['delta_yield']>0 for r in p),yield_loss_over5pct_years=sum(r['delta_yield_percent'] is not None and r['delta_yield_percent']< -5 for r in p),worst_yield_difference=min(r['delta_yield'] for r in p)))
    dump('learning_process_summary.json',progress)
    p=[r for r in pairs if r['checkpoint']==100000];s=progress[-1]
    bg=json.loads((ROOT/'results/sy_forecast_baseline_review_083_20261022/baseline_distribution.json').read_text())
    sd=bg['seed_mean_distribution']['yield_kg_ha']['sample_sd']
    cutoff=max(.01*s['mean_baseline_yield'],.25*sd)
    same_resources=s['mean_forecast_I']<=s['mean_baseline_I']+1e-6 and s['mean_forecast_N']<=s['mean_baseline_N']+1e-6
    basepf=statistics.mean(r['baseline_PFP_N'] for r in p if r['baseline_PFP_N'] is not None)
    pfp_complete=all(r['forecast_PFP_N'] is not None and r['baseline_PFP_N'] is not None for r in p)
    common=s['yield_loss_over5pct_years']<=2 and pfp_complete and s['mean_forecast_PFP_N']>=.99*basepf
    yield_signal=common and same_resources and s['mean_yield_difference']>=cutoff and s['yield_positive_years']>=6
    annual_saving=sum(r['forecast_yield']>=.99*r['baseline_yield'] and r['delta_I']<=1e-6 and r['delta_N']<=1e-6 and (r['delta_I']< -1e-6 or r['delta_N']< -1e-6) for r in p)
    saving=common and same_resources and s['mean_forecast_yield']>=.99*s['mean_baseline_yield'] and (s['mean_forecast_I']<=.9*s['mean_baseline_I'] or s['mean_forecast_N']<=.9*s['mean_baseline_N']) and annual_saving>=6
    dump('main100k_descriptive_assessment.json',dict(**s,descriptive_signal=bool(yield_signal or saving),yield_path=bool(yield_signal),resource_saving_path=bool(saving),yield_signal_threshold_kg_ha=cutoff,baseline_eight_seed_sd=sd,baseline_eight_seed_mean=bg['seed_mean_distribution']['yield_kg_ha']['mean'],note='Single training seed, historical validation reuse and changed input initialization prevent causal or general reliability claims; no automatic expansion.'))
    table='\n'.join(f"|{r['year']}|{r['forecast_yield']:.2f}|{r['baseline_yield']:.2f}|{r['delta_yield']:+.2f}|{r['forecast_I']:.0f}/{r['baseline_I']:.0f}|{r['forecast_N']:.0f}/{r['baseline_N']:.0f}|" for r in p)
    pfp_text='NA' if s['mean_forecast_PFP_N'] is None else f"{s['mean_forecast_PFP_N']:.3f}"
    (OUT/'report_zh.md').write_text(f'''# 089：SY天气输入seed0 100K试点（容器升级后从头重启）

训练请求100000步、实际100080步，主比较模型为原_on_step时点保存的100000（更新数3470）。从头训练，单分支MLP[64,64]、37维输入、滚动窗口为动作日D..D+6。40个固定checkpoint×年份组合完整评估；不择优替换主终点。

|年份|天气输入产量|原seed0产量|差值kg/ha|I 新/原mm|N 新/原kg/ha|
|---|---:|---:|---:|---:|---:|---:|
{table}

主终点平均产量差{s['mean_yield_difference']:+.2f}kg/ha；平均I为{s['mean_forecast_I']:.1f}对{s['mean_baseline_I']:.1f}，N为{s['mean_forecast_N']:.1f}对{s['mean_baseline_N']:.1f}。平均年度PFP_N为{pfp_text}。暂定描述性投入规则信号：{bool(yield_signal or saving)}；不是统计显著性或可靠性证明。详见main100k_descriptive_assessment.json与paired_year_comparison.csv。

比较源为原046_10训练评估表，未混用派生绘图四舍五入数据。旧8seed背景SD约{sd:.2f}kg/ha；同seed编号不表示匹配初始化。2014—2023为已查看历史验证年，不称独立测试。未评估业务预报误差、不报无证据WP_ET/NUE、不扩站/seed。资源用量增加时不得称综合改善。全部原文件保护结果及进程树资源见对应JSON；若protected_files_check未通过须撤回有效完成状态。
''',encoding='utf-8')

def main():
    if '--worker' in sys.argv:
        try:worker(sys.argv[-1])
        except Exception:
            dump(f'FAILED_{sys.argv[-1]}.json',dict(traceback=traceback.format_exc()));raise
        return
    prior_root=ROOT/'results/sy_forecast_action_date_smoke_087_20261022'
    for name,key,value in [('date_gate.json','status','passed'),('smoke_gate.json','status','passed_technical_only'),('postrun_verification.json','status','passed')]:
        assert json.loads((prior_root/name).read_text())[key]==value
    prior_hashes=json.loads((prior_root/'protected_sha256_after.json').read_text())
    for rel,expected in prior_hashes.items():assert sha(ROOT/rel)==expected,f'087 protected file changed:{rel}'
    if '--preflight' in sys.argv:
        import zipfile
        with zipfile.ZipFile(prior_root/'forecast_seed0_ckpt2000.zip') as z:data=json.loads(z.read('data'))
        assert data['num_timesteps']==2000 and data['_n_updates']==65
        print(json.dumps(dict(status='passed_offline_preflight',protected_hashes=len(prior_hashes),smoke_model_steps=data['num_timesteps'],no_simulation=True),ensure_ascii=False))
        return
    if '--continue-after-gates' in sys.argv:
        assert json.loads((OUT/'memory_gate.json').read_text())['status']=='passed'
        assert json.loads((OUT/'upgrade_compatibility_gate.json').read_text())['status']=='passed'
        assert not (OUT/'training_progress.json').exists()
    else:OUT.mkdir(exist_ok=False)
    protected=[ROOT/'src/forecast_engineered_observation_056_057.py',ROOT/'src/forecast_engineered_observation_085_calendar_copy.py',ROOT/'src/forecast_engineered_observation_087_action_phase_copy.py',ROOT/'src/sy_forecast_information_date_087.py',ROOT/'src/sy_forecast_calendar_driver_085.py',ROOT/'src/run_141E1_sya_actionable_weather_encoding_smoke2k.py',ROOT/'src/run_sya_lowIC_binary_timing_maskableppo_042_10.py',ROOT/'sb3_wrapper.py',ROOT/'scripts/run_sy_forecast_action_date_smoke_086.py',ROOT/'DSSAT_auto_validation/multisite_new_cultivar_inputs_013/SY/MZCER048.CUL',ROOT/'DSSAT_auto_validation/multisite_new_cultivar_inputs_013/SY/SOIL.SOL',ROOT/'DSSAT_auto_validation/multisite_new_cultivar_inputs_013/SY/CNSY1201.MZX',ROOT/'weather_clean_qc/all_sites_weather_cleaned_qc.csv',ROOT/'benchmark_results/046_10_sya_originIC_expanded_action_maskableppo/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt100000.zip']
    before={str(p.relative_to(ROOT)):sha(p) for p in protected};dump('protected_sha256_before.json',before)
    baseline_sources=[ROOT/'benchmark_results/046_10_sya_originIC_expanded_action_maskableppo/evaluation/046_10_checkpoint_validation_summary.csv',ROOT/'results/sy_forecast_baseline_review_083_20261022/baseline_distribution.json',ROOT/'prompts/2026-10-22_083_sy_forecast_claude_review_revision.md']
    dump('frozen_baseline_source_sha256.json',{str(p.relative_to(ROOT)):sha(p) for p in baseline_sources})
    dump('execution_prompt_sha256.json',dict(prompt=sha(ROOT/'prompts/2026-10-22_091_sy_forecast_memory_fix_restart.md'),runner=sha(Path(__file__))))
    dump('restart_reason.json',dict(reason='089 memory guard; runtime atexit bound callbacks retained closed environments; copied runner unregisters only after successful close',old_run_preserved='results/sy_forecast_seed0_100k_088_20261022',restart_from_scratch=True,not_resuming_2k=True))
    dump('frozen_plan.json',dict(station='SYA',seed=0,train_years=list(range(2005,2014)),validation_years=list(range(2014,2024)),checkpoints=[25000,50000,75000,100000],main_endpoint=100000,max_actual_steps=100080,evaluation_episodes=40,no_seed_expansion=True,smoke_reused_from=str(prior_root.relative_to(ROOT)),no_training_from_smoke_checkpoint=True,criteria_source='083 frozen provisional descriptive thresholds; not significance tests'))
    try:
        dump('manager_status.json',dict(status='checking_upgrade_compatibility',manager_pid=os.getpid(),evaluations_completed=0))
        if '--continue-after-gates' not in sys.argv:
            watch('memory_probe',768,300)
            watch('compat_2000_2014',768,210)
        if '--gate-only' in sys.argv:
            dump('manager_status.json',dict(status='memory_and_compatibility_gates_passed'))
            return
        dump('manager_status.json',dict(status='training',manager_pid=os.getpid(),evaluations_completed=0))
        watch('train',1024,6*3600)
        completed=[]
        for step in [25000,50000,75000,100000]:
            for year in range(2014,2024):
                stage=f'eval_{step}_{year}'
                dump('manager_status.json',dict(status='evaluating',stage=stage,evaluations_completed=len(completed),manager_pid=os.getpid()))
                watch(stage,768,210)
                completed.append(json.loads((OUT/f'{stage}_summary.json').read_text()))
                dump('evaluation_summaries_partial.json',completed)
        dump('evaluation_summaries.json',completed)
        compare_results(completed)
        dump('result.json',dict(status='completed_100k_and_40_evaluations',formal_training=True,additional_seeds=False))
        dump('manager_status.json',dict(status='completed',evaluations_completed=40,manager_pid=os.getpid()))
    except Exception:
        dump('FAILED.json',dict(traceback=traceback.format_exc(),formal_training=True))
        dump('manager_status.json',dict(status='failed',manager_pid=os.getpid()));raise
    finally:
        after={str(p.relative_to(ROOT)):sha(p) for p in protected};dump('protected_sha256_after.json',after)
        dump('protected_files_check.json',dict(unchanged=before==after))
        if before!=after:
            dump('FAILED_protection.json',dict(error='Protected files changed'))
            dump('manager_status.json',dict(status='failed_protection_check',manager_pid=os.getpid()))
            raise RuntimeError('Protected files changed; do not use completed status')

if __name__=='__main__':main()
