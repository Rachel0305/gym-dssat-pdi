"""Bounded frozen-schedule counterfactual; no training entrypoint."""
from pathlib import Path
import os,sys,json,hashlib,subprocess,csv,time
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/sy_single_event_068_20261029_attempt02'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def source(seed):return ROOT/('results/sy_forecast_seed0_100k_091_20261022' if seed==0 else f'results/sy_forecast_seeds1_7_095_20261022/seed{seed}')
def worker(seed,year,arm):
 import numpy as np,psutil
 assert psutil.virtual_memory().available>1024**3
 job=next(j for j in json.loads((OUT/'frozen_jobs.json').read_text()) if j['seed']==seed and j['year']==year)
 folder=OUT/f'seed{seed}_{year}_{arm}';folder.mkdir(exist_ok=False)
 old=[json.loads(x) for x in (source(seed)/f'eval_100000_{year}_steps.jsonl').open()]
 os.environ['SY_FORECAST_SEED']=str(seed);os.environ.pop('SY_FORECAST_SMOKE',None)
 script=ROOT/'scripts/run_sy_forecast_seed_extension_095.py';code=script.read_text().replace('assert SEED in range(1,8)','assert SEED in range(8)')
 needle="path=OUT/f'forecast_seed{SEED}_ckpt{step}.zip'";assert code.count(needle)==1
 code=code.replace(needle,"path=MODEL_SOURCE/f'forecast_seed{SEED}_ckpt{step}.zip'")
 needle='                    assert mask[action]';assert code.count(needle)==1
 code=code.replace(needle,'                    action=fixed_action(step,mask)\n'+needle)
 ns={'__file__':str(script),'__name__':'isolated068'};exec(compile(code,str(script),'exec'),ns)
 ns.update(OUT=folder,BATCH=OUT,MODEL_SOURCE=source(seed))
 decisions=[]
 def fixed(step,mask):
  assert not (OUT/'STOP_MEMORY.json').exists(),'host memory protection requested stop'
  assert psutil.virtual_memory().available>=512*1024**2,'guest memory <512MiB'
  assert step<len(old),'trajectory horizon exceeded'
  action=job['replacement'] if arm=='intervention' and step==job['target_step'] else old[step]['action']
  assert mask[action],('fixed_future_action_illegal',step,action)
  decisions.append(dict(step=step,source_action=old[step]['action'],executed_action=action))
  return action
 ns['fixed_action']=fixed
 start=time.monotonic();ns['worker'](f'eval_100000_{year}')
 r=json.loads((folder/f'eval_100000_{year}_summary.json').read_text());rows=[json.loads(x) for x in (folder/f'eval_100000_{year}_steps.jsonl').open()]
 assert len(rows)==len(old)
 snap=folder/f'eval_100000_{year}_snapshot/dssat';old_snap=source(seed)/f'eval_100000_{year}_snapshot/dssat'
 for name in ['SOIL.SOL','MZCER048.CUL',f'CNSY{year%100:02d}01.WTH']:assert sha(snap/name)==sha(old_snap/name)
 lines=(snap/'Summary.OUT').read_text().splitlines();h=next(x for x in lines if x.startswith('@'));last=next(x for x in reversed(lines) if x.strip() and x.lstrip()[0].isdigit())
 def val(k):end=h.index(k)+len(k);return float(last[end-5:end])
 assert abs(val('HWAM')-r['yield_kg_ha'])<=1 and val('IRCM')==r['I'] and val('NICM')==r['N'] and r['normal_termination']
 if arm=='baseline':
  expected=json.loads((source(seed)/f'eval_100000_{year}_summary.json').read_text())
  assert all(a['action']==b['action'] and a['mask']==b['mask'] and np.allclose(a['obs'],b['obs'],atol=1e-6,rtol=0) for a,b in zip(rows,old))
  assert abs(r['yield_kg_ha']-expected['yield_kg_ha'])<=1 and r['I']==expected['I'] and r['N']==expected['N']
 else:
  assert sum(x['source_action']!=x['executed_action'] for x in decisions)==1
  expected_i=sum(x['I'] for x in old)+(15 if seed==3 else -15)
  assert r['I']==expected_i and r['N']==sum(x['N'] for x in old)
 dump(folder/'decisions.json',decisions);dump(folder/'technical_gate.json',dict(passed=True,seed=seed,year=year,arm=arm,seconds=time.monotonic()-start,summary_closure=True,physical_inputs_equal=True,model_sha256=sha(source(seed)/f'forecast_seed{seed}_ckpt100000.zip')))
 r.update(seed=seed,arm=arm,target_step=job['target_step']);dump(folder/'result.json',r)
def manager():
 import psutil
 OUT.mkdir(exist_ok=False);jobs=[];protected={}
 for seed in (3,0,5):
  for year in (2014,2018):
   p=source(seed)/f'eval_100000_{year}_steps.jsonl';rows=[json.loads(x) for x in p.open()]
   target=next(r for r in rows if (30<=r['step']<=80 and r['action']==0 and r['mask'][4]) if seed==3) if seed==3 else next(r for r in rows if r['step']>=30 and r['I']==15)
   jobs.append(dict(seed=seed,year=year,target_step=target['step'],original_action=target['action'],replacement=4 if seed==3 else target['action']%4))
   for pp in [p,source(seed)/f'forecast_seed{seed}_ckpt100000.zip',source(seed)/f'eval_100000_{year}_summary.json']:protected[str(pp.relative_to(ROOT))]=sha(pp)
 for p in [Path(__file__),ROOT/'prompt_02/068_sy_single_event_counterfactual.md',ROOT/'scripts/run_sy_forecast_seed_extension_095.py']:protected[str(p.relative_to(ROOT))]=sha(p)
 dump(OUT/'frozen_jobs.json',jobs);dump(OUT/'protected_before.json',protected);results=[]
 try:
  for j in jobs:
   for arm in ('baseline','intervention'):
    assert psutil.virtual_memory().available>=1024**3,'host memory <1GiB'
    cmd=['docker','exec','-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-e','MKL_NUM_THREADS=1','-w','/workspace','nifty_taussig','/opt/gym_dssat_pdi/bin/python','scripts/run_sy_single_event_068.py','--worker',str(j['seed']),str(j['year']),arm]
    with (OUT/f"seed{j['seed']}_{j['year']}_{arm}.log").open('x') as f:
     process=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
     started=time.monotonic();minimum_available=psutil.virtual_memory().available
     while process.poll() is None:
      available=psutil.virtual_memory().available;minimum_available=min(minimum_available,available)
      if available<512*1024**2 or time.monotonic()-started>240:
       dump(OUT/'STOP_MEMORY.json',dict(host_available_bytes=available,elapsed_seconds=time.monotonic()-started,reason='memory_or_timeout'))
      time.sleep(.5)
     dump(OUT/f"seed{j['seed']}_{j['year']}_{arm}_resources.json",dict(minimum_host_available_MiB=minimum_available/1024**2,seconds=time.monotonic()-started))
    assert process.returncode==0,('worker_failed',j,arm)
    results.append(json.loads((OUT/f"seed{j['seed']}_{j['year']}_{arm}/result.json").read_text()))
    dump(OUT/'progress.json',dict(completed=len(results),maximum_runs=12));print(f"completed {len(results)}/12",flush=True)
  pairs=[]
  for j in jobs:
   b=next(r for r in results if r['seed']==j['seed'] and r['year']==j['year'] and r['arm']=='baseline');a=next(r for r in results if r['seed']==j['seed'] and r['year']==j['year'] and r['arm']=='intervention')
   pairs.append(dict(**j,**{f'delta_{k}':a[k]-b[k] for k in ['yield_kg_ha','I','N','PFP_N','reward_sum']},baseline_yield=b['yield_kg_ha'],intervention_yield=a['yield_kg_ha']))
  with (OUT/'paired_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
  unchanged=all(sha(ROOT/p)==v for p,v in protected.items());assert unchanged
  dump(OUT/'verification.json',dict(runs=len(results),training_runs=0,protected_unchanged=unchanged,all_gates_passed=True))
  report=['# SY单事件固定日程反事实','', '先baseline逐日复现，再改变一次操作，其余动作固定。年份2014/2018。只解释这些事件，不外推最优策略。','', '|seed|year|step|Δ产量kg/ha|ΔI mm|ΔN|Δ回报|','|---|---|---|---:|---:|---:|---:|']
  for r in pairs:report.append(f"|{r['seed']}|{r['year']}|{r['target_step']}|{r['delta_yield_kg_ha']:.2f}|{r['delta_I']}|{r['delta_N']}|{r['delta_reward_sum']:.5f}|")
  report+=['','正Δ产量/回报代表相对原日程增加。seed3为增加15mm；seed0/5为删15mm。没有预设可忽略产量损失阈值，故不把小幅损失自动判为冗余。','本轮验证单事件的实际边际影响，不直接定位critic、探索或优化器病因。未执行动态策略补偿，不以本轮重选seed或检查点。']
  (OUT/'report_zh.md').write_text('\n'.join(report),encoding='utf-8')
 except Exception as e:
  dump(OUT/'FAILED.json',dict(error=repr(e),completed=len(results)));raise
if __name__=='__main__':
 if '--worker' in sys.argv:worker(int(sys.argv[-3]),int(sys.argv[-2]),sys.argv[-1])
 else:manager()
