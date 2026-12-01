"""Single-year real-forecast replay in configured project container; no training."""
from pathlib import Path
import sys,json,hashlib,time,tempfile,shutil,traceback,signal

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/sy2014_forecast_permutation_080_20261022';OUT.mkdir(exist_ok=False)
TMP=OUT/'temp';TMP.mkdir();tempfile.tempdir=str(TMP)
for p in [ROOT,ROOT/'src']:sys.path.insert(0,str(p))
sources={};resources=[];start=time.monotonic();env=None
def digest(p):
    p=Path(p);p=p if p.is_absolute() else ROOT/p;p=p.resolve()
    if not p.is_relative_to(ROOT):raise ValueError('Research input outside workspace')
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(262144),b''):h.update(x)
    v=h.hexdigest();sources[p.relative_to(ROOT).as_posix()]=v;return v
def dump(name,x):(OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def monitor(stage):
    import psutil
    rss=psutil.Process().memory_info().rss/1024**2;elapsed=time.monotonic()-start
    resources.append(dict(stage=stage,rss_mb=rss,elapsed_seconds=elapsed))
    print(json.dumps(resources[-1]),flush=True)
    if rss>768 or elapsed>180:raise RuntimeError('Resource/time protection stop')
def alarm_handler(*_):raise TimeoutError('180-second single-year replay deadline')
signal.signal(signal.SIGALRM,alarm_handler);signal.alarm(180)
try:
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    import numpy as np
    import pandas as pd
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.maskable.utils import get_action_masks
    import forecast_engineered_observation_056_057 as forecast
    import ppo_safe_rendering
    from run_141E1_sya_actionable_weather_encoding_smoke2k import patch_contract
    from run_142E2_sya_dual_branch_weather_reader_smoke2k import DualBranchBaseWeatherExtractor
    patch_contract();monitor('dependencies_loaded')
    run=ROOT/'benchmark_results/143E2_sya_originIC_dual_branch_weather_reader_5k'
    cfgpath=run/'configs/143E2_sya_originIC_dual_branch_weather_reader_5k.json';digest(cfgpath);cfg=json.loads(cfgpath.read_text(encoding='utf-8-sig'))
    manifest=json.loads((run/'143E2_run_manifest.json').read_text(encoding='utf-8-sig'));assert cfg==manifest['config']
    modelpath=run/'models/SYA/SYA_half_split_stress_aware_maskableppo_seed0_ckpt5000.zip'
    modelhash=digest(modelpath);assert modelhash=='4dd74a8486c994aa2984090e5c53c1494970c064430cb33468574028feacf23b'
    evaluation=run/'evaluation/143E2_checkpoint_validation_summary.csv';digest(evaluation)
    old=pd.read_csv(evaluation);old=old[old.checkpoint_step.eq(5000)&old.year.eq(2014)].iloc[0]
    tracepath=ROOT/'benchmark_results/143E2_sya_dual_branch_weather_reader_5k_validation/143E2_5k_state_trace.json';digest(tracepath)
    trace=[r for r in json.loads(tracepath.read_text(encoding='utf-8-sig')) if r['year']==2014]
    olddaily=ROOT/old.daily_csv_path;digest(olddaily);daily=pd.read_csv(olddaily)
    target=dict(year=2014,seed=0,checkpoint=5000,yield_kg_ha=float(old.final_grnwt),irrigation_mm=float(old.total_irrigation),nitrogen_kg_ha=float(old.total_n),n_trace_steps=len(trace),tolerances={'yield_kg_ha':.5,'irrigation_mm':1e-6,'nitrogen_kg_ha':1e-6},model_sha256=modelhash)
    dump('target_fixed_before_replay.json',target)
    forecast.engine.LOWIC_INPUT_ROOT=forecast.INPUT_PROFILES['originIC'];forecast.engine.STATION='SYA';forecast.engine.SITES=['SYA']
    forecast.engine.BINARY_IRRIGATION_LEVELS=list(map(float,cfg['actions']['irrigation_levels_mm']));forecast.engine.BINARY_NITROGEN_LEVELS=list(map(float,cfg['actions']['nitrogen_levels_kg_ha']))
    forecast.engine.base03222.SITE_NAMES['SYA']='SY';ppo_safe_rendering.MULTISITE_INPUT_ROOT=forecast.INPUT_PROFILES['originIC']
    forecast.engine.patch_base_module(OUT,OUT/'runtime_record.md',5000,[5000])
    digest(ROOT/'src/run_sya_lowIC_binary_timing_maskableppo_042_10.py')
    dump('wrapper_binding.json',dict(wrapper_class=forecast.engine.base03222.base.StressAwareDiscreteWrapper.__module__+'.'+forecast.engine.base03222.base.StressAwareDiscreteWrapper.__name__,reason='Restore original training patch_base_module call'))
    runtime=forecast.engine.load_config();runtime['paths']['output_root']=OUT.relative_to(ROOT).as_posix()
    selection=forecast.engine.base03222.build_selection(forecast.engine.base03222.load_split());envconfig=forecast.direct_ppo.build_env_config(runtime,selection)
    dump('effective_runtime_config.json',runtime);dump('effective_env_config.json',envconfig)
    oldbuild=forecast.direct_ppo.build_env_args;captured=[]
    def capture_args(*args,**kwargs):
        result=oldbuild(*args,**kwargs);captured.append(result);return result
    forecast.direct_ppo.build_env_args=capture_args
    for p in [Path(manifest['preflight']['source_mzx']),Path(manifest['preflight']['source_mzx']).parent/'MZCER048.CUL',Path(manifest['preflight']['source_mzx']).parent/'SOIL.SOL']:
        digest(p)
    model=MaskablePPO.load(str(modelpath),device='cpu');assert model.num_timesteps==5000 and model.seed==0
    make=forecast.make_forecast_env_factory(forecast.engine.base03222.base.make_env,cfg)
    monitor('before_environment')
    env=make(runtime,envconfig,'SYA',2014,0,'080_sy2014_permuted_forecast',evaluation=True)
    dump('actual_env_args.json',captured)
    for args in captured:
        for p in [args.get('fileX_template_path')]+args.get('auxiliary_file_paths',[]):
            if p:digest(p)
    baselinepath=ROOT/'results/sy2014_corrected_replay_079_20261022/replay_steps.csv';digest(baselinepath)
    baseline=pd.read_csv(baselinepath);bank=baseline[[f'obs_{k}' for k in range(25,37)]].to_numpy(dtype=np.float32)
    permutation=np.random.default_rng(20261022).permutation(len(bank));dump('permutation_fixed_before_replay.json',dict(rng_seed=20261022,donor_step=permutation.tolist(),bank_source=str(baselinepath)))
    obs,info=env.reset();monitor('environment_reset')
    records=[];comparisons=[];totalI=totalN=0.;lastyield=None;done=False;step=0
    while not done and step<int(runtime['runtime']['max_steps']):
        vector=np.asarray(obs,dtype=np.float32).reshape(-1);mask=np.asarray(get_action_masks(env),dtype=bool).reshape(-1)
        assert vector.shape==(37,) and mask.shape==(16,)
        assert step<len(bank)
        real_action,_=model.predict(vector,action_masks=mask,deterministic=True);real_action=int(np.asarray(real_action).reshape(-1)[0])
        supplied=vector.copy();supplied[25:]=bank[permutation[step]]
        assert np.isfinite(supplied).all()
        action,_=model.predict(supplied,action_masks=mask,deterministic=True);action=int(np.asarray(action).reshape(-1)[0]);assert mask[action]
        nxt,reward,terminated,truncated,info=env.step(action)
        ai=dict(env.last_action_info);i=float(ai.get('safe_action_amir',0));n=float(ai.get('safe_action_anfer',0));totalI+=i;totalN+=n
        post=forecast.direct_ppo.latest_observation_dict(env,nxt,info);lastyield=float(forecast.direct_ppo.scalar(post.get('grnwt',float('nan')),float('nan')))
        if step<len(trace):
            prev=trace[step];expected=np.array(prev['base_obs']+prev['real_forecast'],dtype=np.float32);pm=np.array(prev['mask'],dtype=bool)
            comparisons.append(dict(step=step,old_action=prev['actual_action'],new_action=action,action_equal=prev['actual_action']==action,mask_equal=bool(np.array_equal(mask,pm)),base_obs_max_abs_delta=float(np.abs(vector[:25]-expected[:25]).max()),forecast_max_abs_delta=float(np.abs(vector[25:]-expected[25:]).max())))
        row=dict(step=step,action=action,real_forecast_action_same_state=real_action,forecast_changes_action_same_state=action!=real_action,donor_step=int(permutation[step]),legal_actions=int(mask.sum()),safe_irrigation_mm=i,safe_nitrogen_kg_ha=n,total_irrigation_mm=totalI,total_nitrogen_kg_ha=totalN,post_grain_yield=lastyield,terminated=bool(terminated),truncated=bool(truncated),reward=float(reward))
        row.update({f'supplied_forecast_{k}':float(v) for k,v in enumerate(supplied[25:])});row.update({f'obs_{k}':float(v) for k,v in enumerate(vector)});row.update({f'mask_{k}':bool(v) for k,v in enumerate(mask)});row.update({k:v for k,v in ai.items() if isinstance(v,(str,int,float,bool))});records.append(row)
        obs=nxt;done=bool(terminated or truncated);step+=1
        if step%24==0:monitor(f'step_{step}')
    assert done,'Episode did not complete within max steps'
    new=pd.DataFrame(records);cmp=pd.DataFrame(comparisons);new.to_csv(OUT/'replay_steps.csv',index=False);cmp.to_csv(OUT/'state_action_comparison.csv',index=False)
    oldI=pd.to_numeric(daily.safe_action_amir).to_numpy();oldN=pd.to_numeric(daily.safe_action_anfer).to_numpy()
    chain_equal=len(new)==len(daily) and np.allclose(new.safe_irrigation_mm,oldI,atol=1e-6,rtol=0) and np.allclose(new.safe_nitrogen_kg_ha,oldN,atol=1e-6,rtol=0)
    gates=dict(normal_termination=bool(terminated and not truncated),steps_equal=step==len(bank))
    pd.DataFrame(dict(step=range(len(new)),old_action=daily.requested_discrete_action_index,new_action=new.action,old_I=daily.safe_action_amir,new_I=new.safe_irrigation_mm,old_N=daily.safe_action_anfer,new_N=new.safe_nitrogen_kg_ha)).to_csv(OUT/'original_daily_comparison.csv',index=False)
    snap=OUT/'runtime_snapshot';snap.mkdir()
    for p in TMP.iterdir():
        if p.is_dir():shutil.copytree(p,snap/p.name)
        else:shutil.copy2(p,snap/p.name)
    binaries=[]
    for p in snap.rglob('*'):
        if p.is_file() and p.stat().st_size<2000000:digest(p)
    env.close();env=None;monitor('completed')
    assert digest(modelpath)==modelhash
    legal=new.legal_actions.gt(1)
    result=dict(status='completed_diagnostic' if all(gates.values()) else 'failed_gate',year=2014,seed=0,checkpoint=5000,steps=step,yield_kg_ha=lastyield,irrigation_mm=totalI,nitrogen_kg_ha=totalN,yield_delta_from_real=lastyield-target['yield_kg_ha'],irrigation_delta_from_real=totalI-target['irrigation_mm'],nitrogen_delta_from_real=totalN-target['nitrogen_kg_ha'],same_state_changed_actions=int(new.forecast_changes_action_same_state.sum()),multiple_legal_steps=int(legal.sum()),same_state_changed_actions_multiple_legal=int(new.loc[legal,'forecast_changes_action_same_state'].sum()),trajectory_actions_different_from_real=int((new.action.to_numpy()!=baseline.action.to_numpy()).sum()),gates=gates,model_sha256_unchanged=True,training=False,one_permutation_only=True,other_years_run=False,peak_rss_mb=max(r['rss_mb'] for r in resources))
    dump('result.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)
except Exception as exc:
    dump('FAILED.json',dict(error=str(exc),traceback=traceback.format_exc(),training=False,simulation_may_have_started=env is not None));raise
finally:
    signal.alarm(0)
    if env is not None:
        try:env.close()
        except Exception:pass
    dump('resource_usage.json',resources);digest(Path(__file__));digest('prompts/2026-10-22_080_sy2014_forecast_permutation.md');dump('source_sha256.json',sources)
