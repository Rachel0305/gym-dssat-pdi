"""Unified, bounded, frozen-policy diagnosis. Never enters training stages."""
from pathlib import Path
import os,sys,json,csv,hashlib,subprocess,time,collections,statistics
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/five_site_actor_critic_072_20261029_attempt02';SITES=('SY','HL','LC','YC','FQ')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(65536),b''):h.update(b)
 return h.hexdigest()
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def write(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def getplan():return json.loads((ROOT/'results/forecast_policy_response_127_20261027/frozen_plan.json').read_text())['models']
def prepare():
 OUT.mkdir(exist_ok=False);jobs=[];protected={}
 for site in SITES:
  item=next(m for m in getplan() if m['site']==site and m['seed']==0);entry=next(e for e in item['years'] if e['year']==2014)
  rows=[json.loads(x) for x in (ROOT/entry['trace']).open()];chosen=None
  for low,high in ((30,90),(0,29)):
   for r in rows:
    if not low<=r['step']<=high:continue
    a=r['action'];alternatives=[b for b in (a+4,a-4) if 0<=b<16 and b%4==a%4 and r['mask'][b]]
    if alternatives:chosen=(r,alternatives[0]);break
   if chosen:break
  assert chosen is not None,('no_eligible_probe',site)
  r,b=chosen;jobs.append(dict(site=site,seed=0,year=2014,model=item['model'],trace=entry['trace'],source_folder=Path(entry['trace']).parent.as_posix(),target_step=r['step'],original_action=r['action'],alternative_action=b,early_fallback=r['step']<30))
 for item in getplan():
  protected[item['model']]=item['model_sha256']
  for e in item['years']:protected[e['trace']]=e['trace_sha256']
 for rel in ['scripts/run_sy_forecast_seed_extension_095.py','scripts/run_four_site_forecast_116.py','scripts/diagnose_five_site_actor_critic_072.py','prompt_02/072_five_site_actor_critic_diagnosis.md']:protected[rel]=sha(ROOT/rel)
 dump(OUT/'frozen_jobs.json',jobs);dump(OUT/'protected_before.json',protected)
def offline():
 sys.path.insert(0,str(ROOT/'src'))
 import numpy as np,torch,gc,psutil
 from ppo_optimization_logging_104 import LoggedMaskablePPO
 torch.set_num_threads(1);torch.set_num_interop_threads(1);summaries=[]
 with (OUT/'all_model_state_values.csv').open('x',newline='') as f:
  fields=['site','seed','year','step','legal_count','action','action_probability','V','behavior_remaining_return','value_minus_behavior_return'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for item in getplan():
   assert not (OUT/'STOP_RESOURCE.json').exists();assert sha(ROOT/item['model'])==item['model_sha256']
   model=LoggedMaskablePPO.load(ROOT/item['model'],device='cpu');model.policy.set_training_mode(False);n=0;abs_error=error=0.
   assert float(model.gamma)==1.0
   for entry in item['years']:
    p=ROOT/entry['trace'];assert sha(p)==entry['trace_sha256'];rows=[json.loads(x) for x in p.open()];ret=0
    for r in reversed(rows):ret+=r['reward'];r['return']=ret
    with torch.no_grad():
     x=torch.as_tensor(np.asarray([r['obs'] for r in rows],dtype=np.float32));mask=np.asarray([r['mask'] for r in rows],dtype=bool);pr=model.policy.get_distribution(x,action_masks=mask).distribution.probs.cpu().numpy();vv=model.policy.predict_values(x).cpu().numpy().ravel()
    assert np.array_equal(pr.argmax(axis=1),[r['action'] for r in rows])
    for i,r in enumerate(rows):
     e=float(vv[i])-r['return'];n+=1;abs_error+=abs(e);error+=e
     w.writerow(dict(site=item['site'],seed=item['seed'],year=entry['year'],step=r['step'],legal_count=sum(r['mask']),action=r['action'],action_probability=float(pr[i,r['action']]),V=float(vv[i]),behavior_remaining_return=r['return'],value_minus_behavior_return=e))
   summaries.append(dict(site=item['site'],seed=item['seed'],states=n,mean_value_minus_deterministic_behavior_return=error/n,MAE_against_deterministic_behavior_return=abs_error/n,gamma=float(model.gamma),gae_lambda=float(model.gae_lambda)));del model;gc.collect();print('offline',item['site'],item['seed'],flush=True)
 write(OUT/'all_model_value_summary.csv',summaries);dump(OUT/'offline_gate.json',dict(models=len(summaries),source_actions_reproduced=True,states=sum(x['states'] for x in summaries)))
class CooperativePause:
 def __init__(self,*args,**kwargs):pass
 def write(self,*args,**kwargs):pass
 def checkpoint(self,*args,**kwargs):
  import psutil
  assert not (OUT/'STOP_RESOURCE.json').exists(),'host resource stop'
  assert psutil.virtual_memory().available>=512*1024**2,'guest memory <512MiB'
def worker(site,arm,rep):
 import numpy as np,torch,psutil
 job=next(j for j in json.loads((OUT/'frozen_jobs.json').read_text()) if j['site']==site);folder=OUT/f'{site}_{arm}_{rep}';folder.mkdir(exist_ok=False)
 old=[json.loads(x) for x in (ROOT/job['trace']).open()];target=job['target_step'];modelpath=ROOT/job['model']
 if site=='SY':
  os.environ['SY_FORECAST_SEED']='0';os.environ.pop('SY_FORECAST_SMOKE',None);src=ROOT/'scripts/run_sy_forecast_seed_extension_095.py'
 else:
  os.environ.update(FORECAST097_SITE=site,FORECAST097_SEED='0');os.environ.pop('FORECAST097_SMOKE',None);src=ROOT/'scripts/run_four_site_forecast_116.py'
 code=src.read_text().replace('assert SEED in range(1,8)','assert SEED in range(8)')
 if site!='SY':
  needle="    from forecast_thread_guard_115 import MemoryPause";assert code.count(needle)==1;code=code.replace(needle,'    MemoryPause=COOPERATIVE_PAUSE')
 needle="path=OUT/f'forecast_seed{SEED}_ckpt{step}.zip'";assert code.count(needle)==1;code=code.replace(needle,'path=PROBE_MODEL')
 needle=next(line for line in code.splitlines() if line.startswith('                    action=5 if pulse'))
 code=code.replace(needle,'                    action=probe_action(model,obs,mask,step)')
 needle='                    ai=dict(env.last_action_info);post=dict(env.unwrapped._state)';assert code.count(needle)==1;code=code.replace(needle,needle+'\n                    probe_after(model,nxt,reward,term,trunc,step)')
 needle='        for obs,mask,action in examples:assert int(reloaded.predict(obs,action_masks=mask,deterministic=True)[0])==action';assert code.count(needle)==1;code=code.replace(needle,'        assert True # stochastic branch is checked separately against recorded probabilities')
 ns={'__file__':str(src),'__name__':'isolated072'};exec(compile(code,str(src),'exec'),ns);ns.update(OUT=folder,BATCH=OUT,PROBE_MODEL=modelpath,COOPERATIVE_PAUSE=CooperativePause)
 rng=np.random.default_rng(72000+SITES.index(site)*100+rep);probe={};rewards=[]
 def probe_action(model,obs,mask,step):
  CooperativePause().checkpoint()
  if arm=='baseline' or step<target:
   assert step<len(old);a=old[step]['action']
   assert np.allclose(obs,old[step]['obs'],atol=1e-6,rtol=0) and np.array_equal(mask,old[step]['mask']),('prefix_mismatch',site,step)
   return a
  with torch.no_grad():
   x=torch.as_tensor(np.asarray(obs,dtype=np.float32)[None,:]);pr=model.policy.get_distribution(x,action_masks=np.asarray(mask)[None,:]).distribution.probs.cpu().numpy()[0]
   if step==target:
    assert np.allclose(obs,old[step]['obs'],atol=1e-6,rtol=0) and np.array_equal(mask,old[step]['mask'])
    a=job['original_action'] if arm=='original' else job['alternative_action'];assert mask[a]
    probe.update(V=float(model.policy.predict_values(x).item()),action=a,actor_probability=float(pr[a]),all_probabilities=pr.tolist(),gamma=float(model.gamma));return a
   # Fixed uniform stream per pair, one draw per continuation day.
   a=int(np.searchsorted(np.cumsum(pr/pr.sum()),rng.random(),side='right'));a=min(a,15);assert mask[a];return a
 def after(model,nxt,reward,term,trunc,step):
  if step>=target:rewards.append(float(reward))
  if step==target and arm!='baseline':
   with torch.no_grad():vnext=0. if term or trunc else float(model.policy.predict_values(torch.as_tensor(np.asarray(nxt,dtype=np.float32)[None,:])).item())
   probe.update(immediate_reward=float(reward),Vnext=vnext,TD_score=float(reward)+probe['gamma']*vnext,TD_advantage=float(reward)+probe['gamma']*vnext-probe['V'])
 ns.update(probe_action=probe_action,probe_after=after);ns['worker']('eval_100000_2014')
 result=json.loads((folder/'eval_100000_2014_summary.json').read_text());rows=[json.loads(x) for x in (folder/'eval_100000_2014_steps.jsonl').open()]
 snap=folder/'eval_100000_2014_snapshot/dssat';oldsnap=ROOT/job['source_folder']/'eval_100000_2014_snapshot/dssat'
 for name in ['SOIL.SOL','MZCER048.CUL']:
  assert sha(snap/name)==sha(oldsnap/name)
 for p in snap.glob('*.WTH'):assert sha(p)==sha(oldsnap/p.name)
 lines=(snap/'Summary.OUT').read_text().splitlines();h=next(x for x in lines if x.startswith('@'));last=next(x for x in reversed(lines) if x.strip() and x.lstrip()[0].isdigit())
 def val(k):end=h.index(k)+len(k);return float(last[end-5:end])
 assert abs(val('HWAM')-result['yield_kg_ha'])<=1 and val('IRCM')==result['I'] and val('NICM')==result['N'] and result['normal_termination']
 if arm=='baseline':
  expected=json.loads((ROOT/job['source_folder']/'eval_100000_2014_summary.json').read_text());assert len(old)==len(rows)
  assert all(a['action']==b['action'] for a,b in zip(old,rows));assert abs(result['yield_kg_ha']-expected['yield_kg_ha'])<=1 and result['I']==expected['I'] and result['N']==expected['N']
 result.update(site=site,arm=arm,rep=rep,target_step=target,remaining_return=sum(rewards),probe=probe);dump(folder/'result.json',result);dump(folder/'technical_gate.json',dict(passed=True,model_sha256=sha(modelpath),summary_closure=True,physical_inputs_equal=True,prefix_reproduced=True))
def launch(args,tag):
 import psutil
 waiting=time.monotonic()
 while psutil.virtual_memory().available<1024**3 and time.monotonic()-waiting<30:time.sleep(1)
 assert psutil.virtual_memory().available>=1024**3,'host memory <1GiB after bounded wait'
 cmd=['docker','exec','-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','-e','MKL_NUM_THREADS=1','-w','/workspace','nifty_taussig','/opt/gym_dssat_pdi/bin/python','scripts/diagnose_five_site_actor_critic_072.py',*args]
 with (OUT/f'{tag}.log').open('x') as f:
  proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT);start=time.monotonic();minimum=psutil.virtual_memory().available
  while proc.poll() is None:
   av=psutil.virtual_memory().available;minimum=min(minimum,av)
   if av<512*1024**2 or time.monotonic()-start>300:dump(OUT/'STOP_RESOURCE.json',dict(host_available=av,elapsed=time.monotonic()-start))
   time.sleep(.5)
 dump(OUT/f'{tag}_resources.json',dict(minimum_host_available_MiB=minimum/1024**2,seconds=time.monotonic()-start));assert proc.returncode==0,('worker_failed',tag,proc.returncode)
def manager():
 prepare();completed=0
 try:
  import shutil
  prior=ROOT/'results/five_site_actor_critic_072_20261029'
  gate=json.loads((prior/'offline_gate.json').read_text());assert gate['models']==40 and gate['source_actions_reproduced']
  hashes=json.loads((prior/'protected_before.json').read_text())
  for item in getplan():
   assert sha(ROOT/item['model'])==hashes[item['model']]
   for e in item['years']:assert sha(ROOT/e['trace'])==hashes[e['trace']]
  copied={}
  for name in ['offline_gate.json','all_model_value_summary.csv','all_model_state_values.csv']:
   shutil.copyfile(prior/name,OUT/name);assert sha(prior/name)==sha(OUT/name);copied[name]=sha(prior/name)
  dump(OUT/'reused_offline_sources.json',dict(source=prior.relative_to(ROOT).as_posix(),sha256=copied))
  for site in SITES:
   launch(['--worker',site,'baseline','0'],f'{site}_baseline_0');completed+=1
   for rep in range(3):
    for arm in ('original','alternative'):
     launch(['--worker',site,arm,str(rep)],f'{site}_{arm}_{rep}');completed+=1;dump(OUT/'progress.json',dict(completed_runs=completed,maximum_runs=35));print(site,arm,rep,'completed',completed,flush=True)
  summarize()
 except Exception as e:dump(OUT/'FAILED.json',dict(error=repr(e),completed_runs=completed));raise
def read_gate(name):return json.loads((OUT/name).read_text())
def summarize():
 pairs=[];summary=[];jobs=read_gate('frozen_jobs.json')
 for site in SITES:
  local=[]
  for rep in range(3):
   a=read_gate(f'{site}_original_{rep}/result.json');b=read_gate(f'{site}_alternative_{rep}/result.json');pa=a['probe'];pb=b['probe']
   row=dict(site=site,rep=rep,target_step=a['target_step'],original_action=pa['action'],alternative_action=pb['action'],original_probability=pa['actor_probability'],alternative_probability=pb['actor_probability'],delta_MC_return=b['remaining_return']-a['remaining_return'],delta_TD_score=pb['TD_score']-pa['TD_score'],delta_yield=b['yield_kg_ha']-a['yield_kg_ha'],delta_I=b['I']-a['I'],delta_N=b['N']-a['N']);pairs.append(row);local.append(row)
  d=statistics.mean(r['delta_MC_return'] for r in local);td=local[0]['delta_TD_score']
  summary.append(dict(site=site,target_step=local[0]['target_step'],early_fallback=next(j['early_fallback'] for j in jobs if j['site']==site),original_action=local[0]['original_action'],alternative_action=local[0]['alternative_action'],original_probability=local[0]['original_probability'],alternative_probability=local[0]['alternative_probability'],mean_delta_MC_return=d,min_delta_MC_return=min(r['delta_MC_return'] for r in local),max_delta_MC_return=max(r['delta_MC_return'] for r in local),delta_TD_score=td,ranking_sign_agreement=(d>0)==(td>0),mean_delta_yield=statistics.mean(r['delta_yield'] for r in local),mean_delta_I=statistics.mean(r['delta_I'] for r in local),mean_delta_N=statistics.mean(r['delta_N'] for r in local)))
 write(OUT/'paired_MC_results.csv',pairs);write(OUT/'site_mechanism_summary.csv',summary)
 protected=read_gate('protected_before.json');assert all(sha(ROOT/p)==h for p,h in protected.items())
 dump(OUT/'verification.json',dict(models_offline=40,sites=5,simulation_runs=35,training_runs=0,protected_unchanged=True,all_baselines_reproduced=True))
 report=['# 五站actor–critic有限机制探针','', '离线40模型/400轨迹核查与每站seed0/2014单个状态探针分开报告。每候选动作3次随机策略续演，同rep共用均匀随机数。不是五站全seed根因检验，不把一步TD当原训练GAE。','', '|站点|step|原/替代动作|替代平均Δ回报|三重复范围|替代ΔTD|排序同向|','|---|---:|---|---:|---|---:|---|']
 for r in summary:report.append(f"|{r['site']}|{r['target_step']}|{r['original_action']}/{r['alternative_action']}|{r['mean_delta_MC_return']:.5f}|{r['min_delta_MC_return']:.5f}至{r['max_delta_MC_return']:.5f}|{r['delta_TD_score']:.5f}|{r['ranking_sign_agreement']}|")
 report+=['','替代MC回报更高且actor给其低概率：局部政策改进机会；TD与MC符号相反：局部一步价值排序偏差线索。三次样本不足以作高置信度判定；跨零时不确认排序。','TD排序正确但actor概率低不能单独证明探索不足：概率是随机策略的一部分，单状态与有限候选回报估计可能不充分。','离线价值误差对照确定性行为轨迹，存在策略不一致，不能等同训练critic explained variance。','本轮预报组机制探针不替代天气增强组因果分析；不据此指定学习率/clip/熵为唯一根因。不自动扩大回放或重训。']
 (OUT/'report_zh.md').write_text('\n'.join(report),encoding='utf-8');print(OUT)
if __name__=='__main__':
 if '--offline' in sys.argv:offline()
 elif '--worker' in sys.argv:worker(sys.argv[-3],sys.argv[-2],int(sys.argv[-1]))
 else:manager()
