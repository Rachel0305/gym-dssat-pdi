"""Prepare isolated serial forecast transfer. Standard library; no simulation."""
from pathlib import Path
import ast,csv,hashlib,json,zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/four_site_forecast_097_20261022'
PLAN=ROOT/'configs/four_site_forecast_097.json'
RUNNER=ROOT/'scripts/run_four_site_forecast_097.py'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(262144),b''):h.update(b)
    return h.hexdigest()

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))

def main():
    assert not OUT.exists() and not PLAN.exists() and not RUNNER.exists(),'No overwrite'
    source=ROOT/'scripts/run_sy_forecast_seed_extension_095.py'
    text=source.read_text(encoding='utf-8')
    def replace(a,b):
        nonlocal text
        assert text.count(a)==1,(a,text.count(a))
        text=text.replace(a,b)
    replace('"""Bounded SY seed0 forecast100K, copied from passed087. No seed expansion."""',
            '"""097 isolated four-site forecast transfer, derived from095; serial CPU only."""')
    start=text.index("SEED=int(os.environ")
    end=text.index('STARTED=time.monotonic()')
    text=text[:start]+'''PLAN=json.loads((ROOT/'configs/four_site_forecast_097.json').read_text())
SITE=os.environ['FORECAST097_SITE']
SPEC=PLAN['sites'][SITE]
STATION=SPEC['station']
TRAIN_YEARS=SPEC['train_years']
SEED=int(os.environ.get('FORECAST097_SEED','0'))
SMOKE=os.environ.get('FORECAST097_SMOKE')=='1'
assert SEED in range(8)
BATCH=ROOT/PLAN['output_root']
OUT=BATCH/SITE/('smoke_seed0' if SMOKE else f'seed{SEED}')
REQUESTED=2000 if SMOKE else 100000
ACTUAL=((REQUESTED+143)//144)*144
CHECKPOINTS=[2000] if SMOKE else [25000,50000,75000,100000]
BASELINE=ROOT/SPEC['baseline_runs'][str(SEED)]
''' +text[end:]
    replace("engine.LOWIC_INPUT_ROOT=forecast.INPUT_PROFILES['originIC'];engine.STATION='SYA';engine.SITES=['SYA']",
            "engine.LOWIC_INPUT_ROOT=ROOT/SPEC['input_root'];engine.STATION=STATION;engine.SITES=[STATION]")
    replace("engine.base03222.SITE_NAMES['SYA']='SY';ppo_safe_rendering.MULTISITE_INPUT_ROOT=engine.LOWIC_INPUT_ROOT",
            "engine.base03222.SITE_NAMES[STATION]=SITE;ppo_safe_rendering.MULTISITE_INPUT_ROOT=engine.LOWIC_INPUT_ROOT")
    replace("runtime=engine.load_config();runtime['paths']['output_root']=OUT.relative_to(ROOT).as_posix()",
            "runtime=engine.load_config();runtime['paths']['output_root']=OUT.relative_to(ROOT).as_posix();runtime['seed']=SEED;runtime['runtime']['smoke_station']=STATION")
    replace("selection=engine.base03222.build_selection(engine.base03222.load_split())",
            "split=engine.base03222.load_split();assert sorted(split.loc[split['split'].eq('train'),'year'].astype(int))==TRAIN_YEARS;assert sorted(split.loc[split['split'].eq('validation'),'year'].astype(int))==list(range(2014,2024));selection=engine.base03222.build_selection(split)")
    replace("original_make=engine.base03222.base.make_env", "cfg['station_code']=STATION;cfg['site']=SITE;cfg['input_profile']=SPEC['input_profile']\n    original_make=engine.base03222.base.make_env")
    replace("for section in ['ppo','reward','action_safety','discrete_actions']:\n        assert runtime[section]==prior[section],f'Contract drift:{section}'",
            "for section in ['ppo','reward','action_safety','discrete_actions']:\n        assert runtime[section]==prior[section],f'Contract drift:{section}'\n    kwargs=engine.base03222.base.ppo_kwargs(runtime)\n    metadata=next(m for m in SPEC['baseline_metadata'] if m['seed']==SEED)['ppo']\n    assert all(kwargs[k]==v for k,v in metadata.items()),'PPO drift from site baseline archive'\n    assert sha(ROOT/SPEC['source_mzx'])==SPEC['source_mzx_sha256']\n    for rel,h in PLAN['frozen_sha256'].items():assert sha(ROOT/rel)==h,rel\n    dump(f'{stage}_site_contract.json',dict(site=SITE,station=STATION,input_root=str(engine.LOWIC_INPUT_ROOT.relative_to(ROOT)),train_years=TRAIN_YEARS,validation_years=list(range(2014,2024)),effective_ppo=kwargs,appended_weather_features=e1.NORM_FEATURES))\n    if stage=='contract':return")
    replace("base=original_make(runtime,ec,'SYA',year,SEED,tag,evaluation=evaluation)","base=original_make(runtime,ec,STATION,year,SEED,tag,evaluation=evaluation)")
    replace("ReleasingForecastWrapper(base,runtime,ec,cfg,'SYA',year)","ReleasingForecastWrapper(base,runtime,ec,cfg,STATION,year)")
    replace("env=make(2005+cycle%9,f'probe_{cycle}',False)","env=make(TRAIN_YEARS[cycle%len(TRAIN_YEARS)],f'probe_{cycle}',False)")
    replace("snapshot_weather_sha256=sha(OUT/'date_probe2014_snapshot/dssat/CNSY1401.WTH')", "snapshot_weather_sha256=sha(next((OUT/'date_probe2014_snapshot/dssat').glob('*.WTH')))")
    replace("first=int(rows[0]['yrdoy'])", "assert rows and all(int(r['yrdoy']) in daily for r in rows),'Missing independent action-date rows'\n        first=int(rows[0]['yrdoy'])")
    replace("env=SingleActiveRandomYear(runtime,ec,'SYA',list(range(2005,2014)),SEED)","env=SingleActiveRandomYear(runtime,ec,STATION,TRAIN_YEARS,SEED)")
    replace("old=pd.read_csv(BASELINE/'logs/032_22_SYA_training_year_switch_log.csv')\n        observed=[r['year'] for r in env.switch_log]\n        archived_years=old.year.astype(int).tolist()\n        overlap=min(len(observed),len(archived_years))\n        assert observed[:overlap]==archived_years[:overlap],'Year sampling prefix changed'\n        expected_years=np.random.default_rng(SEED).choice(list(range(2005,2014)),size=len(observed)).tolist()\n        assert observed==expected_years,'Independent year RNG sequence changed'",
            "observed=[r['year'] for r in env.switch_log]\n        expected_years=np.random.default_rng(SEED).choice(TRAIN_YEARS,size=len(observed)).tolist()\n        assert observed==expected_years,'Independent year RNG sequence changed'")
    replace("year_sampling_prefix_matches_baseline=True", "independent_year_rng_verified=True,baseline_year_sequence_pairing_claimed=False")
    replace("protected.extend([BASELINE/'evaluation/032_22_checkpoint_validation_summary.csv',BASELINE/'logs/032_22_SYA_training_year_switch_log.csv'])",
            "protected.extend(ROOT/p for p in PLAN['frozen_sha256'])")
    a=text.index("    dump('frozen_plan.json'")
    b=text.index("    try:\n        dump('manager_status",a)
    text=text[:a]+"    dump('frozen_plan.json',dict(site=SITE,station=STATION,seed=SEED,smoke=SMOKE,requested_steps=REQUESTED,actual_steps=ACTUAL,checkpoints=CHECKPOINTS,train_years=TRAIN_YEARS,validation_years=list(range(2014,2024)),runner_sha256=sha(Path(__file__)),plan_sha256=sha(ROOT/'configs/four_site_forecast_097.json'),no_performance_gate=True))\n"+text[b:]
    replace("watch('train',1024,300 if SMOKE else 6*3600)",
            "watch('contract',768,120)\n        if SMOKE:\n            watch('memory_probe',768,300)\n            watch('date_probe',768,210)\n        else:\n            gate=json.loads((BATCH/SITE/'smoke_seed0/result.json').read_text());assert gate['status']=='passed_technical_smoke'\n            assert json.loads((BATCH/SITE/'smoke_seed0/protected_files_check.json').read_text())['unchanged']\n        watch('train',1024,600 if SMOKE else 6*3600)")
    replace("([2014] if SMOKE else range(2014,2024))", "([2014,2018,2023] if SMOKE else range(2014,2024))")
    replace("        dump('result.json',dict(status='passed_technical_smoke'", "        dump('result.json',dict(site=SITE,station=STATION,status='passed_technical_smoke'")
    # Add baseline deterministic replay for each main100K year under the SAME renderer.
    # Only the forecast wrapper is added; baseline policy receives original25 dims.
    replace("action=5 if pulse and step==0 else 0 if pulse else int(model.predict(obs,action_masks=mask,deterministic=True)[0])",
            "action=5 if pulse and step==0 else 0 if pulse else int(model.predict(obs[:25] if tag.startswith('baseline_') else obs,action_masks=mask,deterministic=True)[0])")
    replace("    if stage.startswith('eval_'):", "    if stage.startswith('baseline_'):\n        year=int(stage.split('_')[1]);assert year in range(2014,2024)\n        path=ROOT/SPEC['baseline_models'][str(SEED)]\n        model=MaskablePPO.load(str(path),device='cpu')\n        assert model.observation_space.shape==(25,) and model.num_timesteps==100000\n        _,result,_=rollout(year,stage,model=model)\n        result.update(seed=SEED,model_sha256=sha(path),model_source=str(path.relative_to(ROOT)),steps_file=f'{stage}_steps.jsonl')\n        dump(f'{stage}_summary.json',result);return\n    if stage.startswith('eval_'):")
    replace("        dump('evaluation_summaries.json',completed)", "        dump('evaluation_summaries.json',completed)\n        if not SMOKE:\n            baselines=[]\n            for year in range(2014,2024):\n                stage=f'baseline_{year}';dump('manager_status.json',dict(status='baseline_replay',seed=SEED,stage=stage,pid=os.getpid()))\n                watch(stage,768,210);baselines.append(json.loads((OUT/f'{stage}_summary.json').read_text()));dump('baseline_replays.json',baselines)")
    # Independent worker deadlines; data races must be tolerated by the proven095 helper.
    replace("if len(samples)%30==0 and directory_bytes(OUT)>2*1024**3", "if len(samples)%60==0 and directory_bytes(OUT)>2*1024**3")
    ast.parse(text)
    RUNNER.write_text(text,encoding='utf-8')
    registry=list(csv.DictReader((ROOT/'results/evidence_forecast_audit_075_20261022/model_identity_metadata_80.csv').open(encoding='utf-8-sig')))
    specs={};frozen={}
    paths=['configs/143E2_sya_originIC_dual_branch_weather_reader_5k.json',
           'src/forecast_engineered_observation_087_action_phase_copy.py','src/sy_forecast_information_date_087.py',
           'src/sy_forecast_calendar_driver_085.py','src/ppo_safe_rendering.py','src/sy_forecast_disk_guard_095.py',
           'src/run_141E1_sya_actionable_weather_encoding_smoke2k.py','src/run_sya_lowIC_binary_timing_maskableppo_042_10.py',
           'src/run_sya_lowIC_ppo_late_irrigation_reserve_mask_040_36.py','src/run_all_year_direct_action_safe_ppo.py',
           'scripts/run_sy_forecast_seed_extension_095.py','results/sy_forecast_action_date_smoke_087_20261022/smoke_runtime.json',
           'scripts/manage_four_site_forecast_097.py','scripts/prepare_four_site_forecast_097.py','scripts/run_four_site_forecast_097.py',
           'prompts/2026-10-22_097_four_site_forecast_serial.md']
    for site,num,station,profile in [('HL','054','HLA','lowIC'),('LC','053','LCA','lowIC'),('YC','055','YCA','lowIC'),('FQ','051','FQA','originIC')]:
        cfgpath=next((ROOT/'configs').glob(f'{num}_00_*expanded_action_maskableppo.json'))
        cfg=read(cfgpath);paths.append(str(cfgpath.relative_to(ROOT)))
        root='DSSAT_auto_validation/multisite_new_cultivar_inputs_013'+('_lowIC_manual' if profile=='lowIC' else '')
        folder=ROOT/root/site
        mzx=folder/('CNHL0701_corrected_IC123.MZX' if site=='HL' else f'CN{site}0801.MZX')
        assert mzx.exists()
        years=cfg['scope']['train_years'];assert years==list(range(2004 if site in ['HL','YC'] else 2005,2014))
        for y in years+list(range(2014,2024)):
            w=folder/f'CN{site}{y%100:02d}01.WTH'
            if not w.exists():
                aliases=list(folder.glob(f'{w.stem}*.WTH'));assert len(aliases)==1;w=aliases[0]
            paths.append(str(w.relative_to(ROOT)))
        paths.extend(str(p.relative_to(ROOT)) for p in [mzx,folder/'SOIL.SOL',folder/'MZCER048.CUL'])
        models={};runs={};meta=[]
        for seed in range(8):
            r=[r for r in registry if r['site']==site and r['regime']=='historical' and int(r['seed'])==seed];assert len(r)==1;r=r[0]
            model=ROOT/r['model_path'];assert sha(model)==r['sha256']
            with zipfile.ZipFile(model) as z:
                assert z.testzip() is None
                data=json.loads(z.read('data'))
            assert data['seed']==seed and data['num_timesteps']==100000
            for k,v in dict(n_steps=144,batch_size=144,n_epochs=5,gamma=1.,gae_lambda=1.,ent_coef=.01).items():assert data[k]==v,(site,seed,k,data[k])
            assert data['policy_kwargs']['net_arch']==[64,64],(site,seed,data['policy_kwargs'])
            models[str(seed)]=str(model.relative_to(ROOT)).replace('\\','/')
            run=model.parent if site=='YC' else model.parents[2]
            if site=='YC':run=model.parents[1]
            runs[str(seed)]=str(run.relative_to(ROOT)).replace('\\','/')
            paths.append(models[str(seed)])
            meta.append(dict(seed=seed,sha256=r['sha256'],ppo={k:data[k] for k in ['n_steps','batch_size','n_epochs','gamma','gae_lambda','ent_coef','learning_rate','policy_kwargs']}))
        specs[site]=dict(station=station,input_profile=profile,input_root=root,source_mzx=str(mzx.relative_to(ROOT)).replace('\\','/'),source_mzx_sha256=sha(mzx),train_years=years,validation_years=list(range(2014,2024)),baseline_models=models,baseline_runs=runs,baseline_metadata=meta)
    for rel in paths:frozen[rel.replace('\\','/')]=sha(ROOT/rel)
    plan=dict(output_root=str(OUT.relative_to(ROOT)).replace('\\','/'),site_order=['HL','LC','YC','FQ'],seeds=list(range(8)),sites=specs,frozen_sha256=frozen,sy_dependency='results/sy_forecast_seeds1_7_095_20261022/batch_status.json',threads=1,concurrent_simulations=1,total_deadline_hours=72,notes=['Each site smoke2K plus date/memory gate before seed0..7 100K.','Same numeric seeds do not imply matched initialization.','Baseline100K replayed with current identical inputs,25dim policy; no causal claim of information value.','Do not claim archive baseline year schedule pairing, especially YC.'])
    PLAN.write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    OUT.mkdir()
    (OUT/'preparation.json').write_text(json.dumps(dict(status='static_preflight_passed',models_verified=32,site_order=plan['site_order'],frozen_files=len(frozen),new_runner_sha256=sha(RUNNER),simulations_started=False),indent=2),encoding='utf-8')
    print((OUT/'preparation.json').read_text())

if __name__=='__main__':main()
