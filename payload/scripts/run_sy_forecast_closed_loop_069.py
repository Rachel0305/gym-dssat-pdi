"""Inference-only, controlled forecast-channel perturbation in closed loop."""
from pathlib import Path
import json,os,sys,csv,hashlib,subprocess,time
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/sy_forecast_closed_loop_069_20261029'
SEEDS=(0,1,3);YEARS=(2014,2018);ARMS=('correct','zero','shift28')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(65536),b''):h.update(b)
 return h.hexdigest()
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def source(s):return ROOT/('results/sy_forecast_seed0_100k_091_20261022' if s==0 else f'results/sy_forecast_seeds1_7_095_20261022/seed{s}')
def worker(seed,year,arm):
 import numpy as np,psutil
 assert seed in SEEDS and year in YEARS and arm in ARMS
 folder=OUT/f'seed{seed}_{year}_{arm}';folder.mkdir(exist_ok=False)
 old=[json.loads(x) for x in (source(seed)/f'eval_100000_{year}_steps.jsonl').open()]
 os.environ['SY_FORECAST_SEED']=str(seed);os.environ.pop('SY_FORECAST_SMOKE',None)
 original=ROOT/'scripts/run_sy_forecast_seed_extension_095.py';code=original.read_text().replace('assert SEED in range(1,8)','assert SEED in range(8)')
 needle="path=OUT/f'forecast_seed{SEED}_ckpt{step}.zip'";assert code.count(needle)==1;code=code.replace(needle,"path=MODEL_SOURCE/f'forecast_seed{SEED}_ckpt{step}.zip'")
 needle='                    action=5 if pulse and step==0 else 0 if pulse else int(model.predict(obs,action_masks=mask,deterministic=True)[0])'
 assert code.count(needle)==1;code=code.replace(needle,'                    action=policy_action(model,obs,mask,step)')
 # Original first-four-state reload test assumes unmodified input; verify against actual policy input instead.
 needle='        for obs,mask,action in examples:assert int(reloaded.predict(obs,action_masks=mask,deterministic=True)[0])==action'
 assert code.count(needle)==1;code=code.replace(needle,'        validate_reloaded(reloaded)')
 ns={'__file__':str(original),'__name__':'isolated069'};exec(compile(code,str(original),'exec'),ns);ns.update(OUT=folder,BATCH=OUT,MODEL_SOURCE=source(seed))
 examples=[];changed=0
 with (folder/'policy_inputs.jsonl').open('x') as log:
  def policy_action(model,obs,mask,step):
   nonlocal changed
   assert not (OUT/'STOP_RESOURCE.json').exists(),'host resource stop'
   assert psutil.virtual_memory().available>=512*1024**2,'guest memory <512MiB'
   supplied=obs.copy();donor=None
   if arm=='zero':supplied[25:]=0
   if arm=='shift28':donor=(step+28)%len(old);supplied[25:]=old[donor]['obs'][25:]
   assert np.array_equal(supplied[:25],obs[:25]);assert np.isfinite(supplied).all()
   changed+=int(not np.allclose(supplied[25:],obs[25:],atol=1e-7,rtol=0))
   action=int(model.predict(supplied,action_masks=mask,deterministic=True)[0]);assert mask[action]
   if len(examples)<4:examples.append((supplied.copy(),mask.copy(),action))
   log.write(json.dumps(dict(step=step,donor_step=donor,true_forecast=obs[25:].tolist(),policy_forecast=supplied[25:].tolist(),action=action,legal_count=int(mask.sum())))+'\n');log.flush();return action
  def validate(model):
   for obs,mask,action in examples:assert int(model.predict(obs,action_masks=mask,deterministic=True)[0])==action
  ns.update(policy_action=policy_action,validate_reloaded=validate);ns['worker'](f'eval_100000_{year}')
 rows=[json.loads(x) for x in (folder/f'eval_100000_{year}_steps.jsonl').open()];r=json.loads((folder/f'eval_100000_{year}_summary.json').read_text())
 snap=folder/f'eval_100000_{year}_snapshot/dssat';old_snap=source(seed)/f'eval_100000_{year}_snapshot/dssat'
 for name in ('SOIL.SOL','MZCER048.CUL',f'CNSY{year%100:02d}01.WTH'):assert sha(snap/name)==sha(old_snap/name)
 lines=(snap/'Summary.OUT').read_text().splitlines();h=next(x for x in lines if x.startswith('@'));last=next(x for x in reversed(lines) if x.strip() and x.lstrip()[0].isdigit())
 def val(k):end=h.index(k)+len(k);return float(last[end-5:end])
 assert abs(val('HWAM')-r['yield_kg_ha'])<=1 and val('IRCM')==r['I'] and val('NICM')==r['N'] and r['normal_termination']
 if arm=='correct':
  expected=json.loads((source(seed)/f'eval_100000_{year}_summary.json').read_text())
  assert len(rows)==len(old) and all(a['action']==b['action'] and a['mask']==b['mask'] and np.allclose(a['obs'],b['obs'],atol=1e-6,rtol=0) for a,b in zip(rows,old))
  assert abs(r['yield_kg_ha']-expected['yield_kg_ha'])<=1 and r['I']==expected['I'] and r['N']==expected['N']
 else:assert changed>0
 r.update(seed=seed,arm=arm,input_changed_steps=changed,action_difference_from_original=sum(a['action']!=b['action'] for a,b in zip(rows,old)),extra_or_missing_steps=len(rows)-len(old))
 dump(folder/'result.json',r);dump(folder/'technical_gate.json',dict(passed=True,summary_closure=True,physical_inputs_equal=True,correct_reproduced=arm=='correct',model_sha256=sha(source(seed)/f'forecast_seed{seed}_ckpt100000.zip')))
def manager():
 import psutil
 OUT.mkdir(exist_ok=False);protected={}
 for s in SEEDS:
  for y in YEARS:
   for p in [source(s)/f'eval_100000_{y}_steps.jsonl',source(s)/f'eval_100000_{y}_summary.json',source(s)/f'forecast_seed{s}_ckpt100000.zip']:protected[str(p.relative_to(ROOT))]=sha(p)
 for p in [Path(__file__),ROOT/'scripts/run_sy_forecast_seed_extension_095.py',ROOT/'prompt_02/069_sy_forecast_closed_loop.md']:protected[str(p.relative_to(ROOT))]=sha(p)
 dump(OUT/'protected_before.json',protected);dump(OUT/'frozen_protocol.json',dict(seeds=SEEDS,years=YEARS,arms=ARMS,maximum_runs=18,training_runs=0,minimum_start_host_MiB=1024,minimum_running_MiB=512));results=[]
 try:
  for s in SEEDS:
   for y in YEARS:
    for arm in ARMS:
     assert psutil.virtual_memory().available>=1024**3,'host memory <1GiB'
     cmd=['docker','exec','-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-e','MKL_NUM_THREADS=1','-w','/workspace','nifty_taussig','/opt/gym_dssat_pdi/bin/python','scripts/run_sy_forecast_closed_loop_069.py','--worker',str(s),str(y),arm]
     with (OUT/f'seed{s}_{y}_{arm}.log').open('x') as f:
      p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT);start=time.monotonic();minimum=psutil.virtual_memory().available
      while p.poll() is None:
       available=psutil.virtual_memory().available;minimum=min(minimum,available)
       if available<512*1024**2 or time.monotonic()-start>240:dump(OUT/'STOP_RESOURCE.json',dict(available_bytes=available,elapsed=time.monotonic()-start))
       time.sleep(.5)
     dump(OUT/f'seed{s}_{y}_{arm}_resources.json',dict(minimum_host_available_MiB=minimum/1024**2,seconds=time.monotonic()-start))
     assert p.returncode==0,('worker_failed',s,y,arm)
     results.append(json.loads((OUT/f'seed{s}_{y}_{arm}/result.json').read_text()));dump(OUT/'progress.json',dict(completed=len(results),maximum=18));print(f'completed {len(results)}/18',flush=True)
  pairs=[]
  for r in results:
   if r['arm']=='correct':continue
   b=next(x for x in results if x['seed']==r['seed'] and x['year']==r['year'] and x['arm']=='correct')
   pairs.append(dict(seed=r['seed'],year=r['year'],arm=r['arm'],**{f'delta_{k}':r[k]-b[k] for k in ('yield_kg_ha','I','N','PFP_N','reward_sum')},action_differences=r['action_difference_from_original'],input_changed_steps=r['input_changed_steps']))
  with (OUT/'paired_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
  assert all(sha(ROOT/p)==v for p,v in protected.items())
  dump(OUT/'verification.json',dict(runs=len(results),training_runs=0,all_gates_passed=True,protected_unchanged=True))
  report=['# SY预报通道闭环对比','', 'Δ=破坏预报臂−正确预报臂。三个臂起点与实际驱动相同；闭环后状态允许不同。','', '|seed|year|臂|动作不同天数|Δ产量kg/ha|ΔI|ΔN|Δ回报|','|---|---|---|---:|---:|---:|---:|---:|']
  for r in pairs:report.append(f"|{r['seed']}|{r['year']}|{r['arm']}|{r['action_differences']}|{r['delta_yield_kg_ha']:.3f}|{r['delta_I']}|{r['delta_N']}|{r['delta_reward_sum']:.6f}|")
  report+=['','zero是归一化预报通道置零破坏，不是无预报重新训练基线；shift28是错误时序敏感性，不代表真实业务预测误差。','无变化说明这些现有模型在这些案例没有表现出可测闭环预报收益，不证明天气不可预测、不重要或没有潜在决策价值。任何变化需同时看产量与资源，不以动作变化本身判预报有效。']
  (OUT/'report_zh.md').write_text('\n'.join(report),encoding='utf-8')
 except Exception as e:dump(OUT/'FAILED.json',dict(error=repr(e),completed=len(results)));raise
if __name__=='__main__':
 if '--worker' in sys.argv:worker(int(sys.argv[-3]),int(sys.argv[-2]),sys.argv[-1])
 else:manager()
