"""Bounded staged forecast preflight. Container only; no automatic formal training."""
from pathlib import Path
import sys, os, json, csv, hashlib, time, signal, subprocess, traceback, tempfile, shutil

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'/os.environ.get('SY084_OUTPUT_NAME','sy_forecast_preflight_smoke_084_20261022')
assert OUT.resolve().is_relative_to((ROOT/'results').resolve())

def dump(name,obj):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8')

def digest(p):
    p=Path(p).resolve();assert p.is_relative_to(ROOT),str(p)
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(262144),b''):h.update(b)
    return h.hexdigest()

def monitor_stage(stage,seconds,limit):
    import psutil
    assert psutil.virtual_memory().available>=4*1024**3,'Available RAM below4GiB'
    started=time.monotonic();resources=[]
    log=(OUT/f'{stage}.log').open('w',encoding='utf-8')
    child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker',stage],stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
    try:
        while child.poll() is None:
            procs=[psutil.Process(child.pid)]
            try:procs+=procs[0].children(recursive=True)
            except psutil.Error:pass
            rss=0
            for p in procs:
                try:rss+=p.memory_info().rss
                except psutil.Error:pass
            elapsed=time.monotonic()-started
            resources.append(dict(elapsed_seconds=elapsed,process_tree_rss_mib=rss/1024**2))
            if rss>limit*1024**2 or elapsed>seconds:
                raise RuntimeError(f'{stage} resource deadline exceeded')
            if len(resources)%30==0:
                size=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
                if size>2*1024**3:raise RuntimeError('Output2GiB limit')
            time.sleep(1)
        if child.returncode:raise RuntimeError(f'{stage} failed; see{stage}.log')
    finally:
        if child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=5)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        log.close();dump(f'{stage}_resources.json',resources)

def worker(stage):
    tmp=OUT/f'temp_{stage}';tmp.mkdir(exist_ok=False);tempfile.tempdir=str(tmp)
    for p in [ROOT,ROOT/'src']:sys.path.insert(0,str(p))
    import torch, numpy as np, pandas as pd
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.maskable.utils import get_action_masks
    import forecast_engineered_observation_056_057 as f
    import ppo_safe_rendering
    from run_141E1_sya_actionable_weather_encoding_smoke2k import patch_contract,raw_actionable_encoding,normalize_actionable_encoding
    patch_contract()
    cfg=json.loads((ROOT/'configs/143E2_sya_originIC_dual_branch_weather_reader_5k.json').read_text())
    f.engine.LOWIC_INPUT_ROOT=f.INPUT_PROFILES['originIC'];f.engine.STATION='SYA';f.engine.SITES=['SYA']
    f.engine.BINARY_IRRIGATION_LEVELS=[0.,15.,30.,45.];f.engine.BINARY_NITROGEN_LEVELS=[0.,40.,80.,120.]
    f.engine.base03222.SITE_NAMES['SYA']='SY';ppo_safe_rendering.MULTISITE_INPUT_ROOT=f.INPUT_PROFILES['originIC']
    f.engine.patch_base_module(OUT,OUT/'runtime_record.md',2000,[1000,2000])
    runtime=f.engine.load_config();runtime['paths']['output_root']=OUT.relative_to(ROOT).as_posix()
    selection=f.engine.base03222.build_selection(f.engine.base03222.load_split())
    ec=f.direct_ppo.build_env_config(runtime,selection)
    weather=f._weather_table(runtime,'SYA');scales=cfg['forecast_features']['scales']
    dump('effective_runtime_config.json',runtime);dump('effective_env_config.json',ec)
    argslist=[];oldargs=f.direct_ppo.build_env_args
    def capture(*a,**kw):
        result=oldargs(*a,**kw);argslist.append(result);dump('actual_env_args.json',argslist);return result
    f.direct_ppo.build_env_args=capture
    def chain(env):
        result=[];seen=set()
        while id(env) not in seen:
            seen.add(id(env));result.append(type(env).__module__+'.'+type(env).__name__)
            if 'env' not in vars(env):break
            env=vars(env)['env']
        return result
    def independent(date):
        w=weather[(weather.date>=date+pd.Timedelta(days=1))&(weather.date<=date+pd.Timedelta(days=7))].sort_values('date')
        assert len(w)==7 and w.date.nunique()==7 and w[['rain','tmax','tmin','srad']].notna().all().all()
        r=w.rain.to_numpy();wet=np.flatnonzero(r>=scales['rain_day_threshold_mm'])
        return dict(rain_next1_mm=float(r[0]),rain_next3_mm=float(sum(r[:3])),rain_next7_mm=float(sum(r)),rain_max_next7_mm=float(max(r)),rain_days_next7=float(sum(r>=scales['rain_day_threshold_mm'])),first_rain_lead_days=float(wet[0]+1 if len(wet) else 7),tmax_mean_next7_c=float(w.tmax.mean()),tmax_max_next7_c=float(w.tmax.max()),tmin_mean_next7_c=float(w.tmin.mean()),srad_mean_next7_mj_m2=float(w.srad.mean()),valid_days_next7=7.,dry_spell_next7_flag=float(sum(r)<=scales['dry_spell_next7_mm']))
    # All source-year decision-window ranges; do not use outcomes to select dates.
    feature_rows=[];anchors={}
    for year in range(2005,2024):
        plant=pd.Timestamp(f.direct_ppo.find_year(ec,'SYA',year)['planting_date'])
        for date in pd.date_range(plant,plant+pd.Timedelta(days=160)):
            raw=raw_actionable_encoding(weather,date,scales);ref=independent(date)
            assert all(abs(raw[k]-ref[k])<1e-6 for k in ref)
            norm=normalize_actionable_encoding(raw,scales)
            assert np.isfinite(list(norm.values())).all()
            feature_rows.append(dict(year=year,date=str(date.date()),**{f'raw_{k}':v for k,v in raw.items()},**{f'norm_{k}':v for k,v in norm.items()}))
        in_season=weather[(weather.date>=plant+pd.Timedelta(days=2))&(weather.date<=plant+pd.Timedelta(days=125))]
        anchor=in_season.sort_values(['rain','date'],ascending=[False,True]).iloc[0]
        anchors[year]=dict(date=str(anchor.date.date()),rain=float(anchor.rain))
    pd.DataFrame(feature_rows).to_csv(OUT/'feature_ranges_all_years_daily.csv',index=False)
    pd.DataFrame(feature_rows).select_dtypes('number').describe().to_csv(OUT/'feature_range_summary.csv')
    dump('anchors_fixed_before_simulation.json',anchors)
    modelpath=ROOT/'benchmark_results/046_10_sya_originIC_expanded_action_maskableppo/models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt100000.zip'
    assert digest(modelpath)=='93cea0fd40c6a04becd810e7ce2c02d69e43ad6661b7dcd99543f50c739e9d1c'
    baseline=MaskablePPO.load(str(modelpath),device='cpu')
    assert baseline.num_timesteps==100000 and baseline._n_updates==3470
    dump('baseline_policy.txt.json',dict(policy=str(baseline.policy),parameters=sum(p.numel() for p in baseline.policy.parameters()),observation_shape=baseline.observation_space.shape,n_steps=baseline.n_steps))
    if stage!='probes':raise RuntimeError('Smoke requires completed runtime date gate, implemented only after probe evidence review')
    results=[]
    for year in [2005,2014]:
        signal.alarm(180);env=None
        try:
            env=f.engine.base03222.base.make_env(runtime,ec,'SYA',year,0,f'084_probe_{year}',evaluation=year==2014)
            dump(f'wrapper_chain_{year}.json',chain(env))
            assert 'LateIrrigationReserveMaskWrapper' in chain(env)[0]
            obs,info=env.reset();rawenv=env.unwrapped
            dump(f'raw_instance_fields_{year}.json',dict(fields=list(vars(rawenv)),observation_variables=getattr(rawenv,'observation_variables',None),context_variables=getattr(rawenv,'context_variables',None),raw_state=getattr(rawenv,'_state',{}),context=getattr(rawenv,'context',{})))
            plant=pd.Timestamp(f.direct_ppo.find_year(ec,'SYA',year)['planting_date']);data=[]
            path=OUT/f'probe_{year}_steps.jsonl'
            with path.open('w',encoding='utf-8') as log:
                for step in range(260):
                    latest=f.direct_ppo.latest_observation_dict(env,obs,info)
                    dap=f.direct_ppo.scalar(latest.get('dap',0),0)
                    date=plant+pd.Timedelta(days=int(round(dap))-1) if dap>0 else plant
                    raw=raw_actionable_encoding(weather,date,scales);ref=independent(date)
                    assert all(abs(raw[k]-ref[k])<1e-6 for k in ref)
                    mask=np.asarray(get_action_masks(env),dtype=bool);assert np.asarray(obs).shape==(25,) and mask.shape==(16,)
                    action=0 if year==2005 else int(baseline.predict(obs,action_masks=mask,deterministic=True)[0])
                    prestate=getattr(rawenv,'_state',{})
                    # Capture live state including any DSSAT calendar fields, without inventing dates.
                    row=dict(step=step,dap=dap,derived_observation_date=str(date.date()),window_first=str((date+pd.Timedelta(days=1)).date()),window_last=str((date+pd.Timedelta(days=7)).date()),raw_state=prestate,observation_dict=latest,action=action,legal_before=int(mask.sum()),raw_forecast=raw)
                    obs,reward,term,trunc,info=env.step(action)
                    ai=dict(env.last_action_info)
                    row.update(reward=float(reward),terminated=bool(term),truncated=bool(trunc),action_info=ai,post_raw_state=getattr(rawenv,'_state',{}))
                    log.write(json.dumps(row,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v))+'\n');log.flush();data.append(row)
                    if term or trunc:break
                assert term and not trunc
            simple=[]
            for r in data:
                simple.append(dict(step=r['step'],dap=r['dap'],date=r['derived_observation_date'],window_first=r['window_first'],window_last=r['window_last'],action=r['action'],safe_I=r['action_info']['safe_action_amir'],safe_N=r['action_info']['safe_action_anfer'],post_mask_count=r['action_info']['mask_valid_action_count'],next1_rain=r['raw_forecast']['rain_next1_mm']))
            pd.DataFrame(simple).to_csv(OUT/f'probe_{year}_steps.csv',index=False)
            # Preserve generated DSSAT outputs before close removes its workspace-local temp folder.
            snap=OUT/f'runtime_snapshot_{year}';snap.mkdir()
            for p in tmp.iterdir():
                if p.is_dir():shutil.copytree(p,snap/p.name)
                else:shutil.copy2(p,snap/p.name)
            last=f.direct_ppo.latest_observation_dict(env,obs,info)
            result=dict(year=year,steps=len(data),yield_kg_ha=f.direct_ppo.scalar(last.get('grnwt',float('nan'))),I=sum(r['safe_I'] for r in simple),N=sum(r['safe_N'] for r in simple))
            if year==2014:
                old=pd.read_csv(ROOT/'benchmark_results/046_10_sya_originIC_expanded_action_maskableppo/evaluation/046_10_checkpoint_validation_summary.csv')
                target=old[old.year.eq(year)&old.checkpoint_step.eq(100000)].iloc[0]
                daily=pd.read_csv(ROOT/target.daily_csv_path)
                gates=dict(length=len(daily)==len(simple),actions=np.array_equal(daily.requested_discrete_action_index,np.array([r['action'] for r in simple])),I_sequence=np.allclose(daily.safe_action_amir,[r['safe_I'] for r in simple],atol=1e-6,rtol=0),N_sequence=np.allclose(daily.safe_action_anfer,[r['safe_N'] for r in simple],atol=1e-6,rtol=0),post_mask=np.array_equal(daily.mask_valid_action_count,[r['post_mask_count'] for r in simple]),yield_equal=abs(float(target.final_grnwt)-result['yield_kg_ha'])<=.5)
                result['reproduction_gates']={k:bool(v) for k,v in gates.items()}
                dump('baseline2014_reproduction.json',result)
                assert all(gates.values()),'046_10 baseline reproduction failed'
            results.append(result);dump('probe_results.json',results)
        finally:
            signal.alarm(0)
            if env is not None:env.close()
    dump('probes_complete.json',dict(status='episodes_complete_pending_independent_calendar_evidence_review',training_started=False,episodes=results))

def main():
    if '--worker' in sys.argv:
        try:worker(sys.argv[-1])
        except Exception:
            dump(f'FAILED_{sys.argv[-1]}.json',dict(traceback=traceback.format_exc()));raise
        return
    OUT.mkdir(exist_ok=False)
    dump('authorization.json',dict(scope='083 A+B only',no_formal_training=True,maximum_probe_episodes=2,maximum_smoke_steps=2016,maximum_smoke_evaluations=3))
    dump('source_sha256.json',{str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),ROOT/'prompts/2026-10-22_084_sy_forecast_preflight_and_smoke.md',ROOT/'src/run_sya_lowIC_binary_timing_maskableppo_042_10.py',ROOT/'src/run_141E1_sya_actionable_weather_encoding_smoke2k.py',ROOT/'sb3_wrapper.py']})
    try:monitor_stage('probes',420,768)
    except Exception:
        dump('FAILED.json',dict(traceback=traceback.format_exc(),training_started=False));raise

if __name__=='__main__':main()
