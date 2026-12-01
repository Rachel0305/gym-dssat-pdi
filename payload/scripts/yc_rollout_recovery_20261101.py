"""Rollout-boundary recovery with deterministic environment replay; self-owned packages only."""
from pathlib import Path
import csv,json,os,pickle,random,hashlib,time,types
import numpy as np
FIELDS=['timesteps','updates','approx_kl','entropy_loss','entropy_estimate','policy_gradient_loss','value_loss','loss','clip_fraction','clip_range','explained_variance','learning_rate']
def append_metrics(path,model):
 values=model.logger.name_to_value
 if 'train/approx_kl' not in values:return
 row={k:values.get('train/'+k,'') for k in FIELDS};row['timesteps']=int(model.num_timesteps);row['updates']=getattr(model,'_n_updates',None)
 ent=values.get('train/entropy_loss');row['entropy_estimate']=-float(ent) if ent is not None else ''
 exists=path.exists()
 with path.open('a',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=FIELDS)
  if not exists:w.writeheader()
  w.writerow(row)
def install(m,run):
 import torch
 run=Path(run);history=[];old_step=m.ScheduledEpisodeEnv._step;original=m.TrainingCallback
 def step(env,action):
  result=old_step(env,action);history.append(int(np.asarray(action).item()));return result
 m.ScheduledEpisodeEnv._step=step
 class RecoveryCallback(original):
  def __init__(self,*args,**kwargs):
   super().__init__(*args,**kwargs);outer=self;self.last_package=0
   def save(cb,force=False):
    model=cb.model;n=int(model.num_timesteps)
    append_metrics(run/'training_metrics.csv',model)
    if n<=0 or (not force and n-outer.last_package<5000):return
    # A full batch of collected actions must correspond to the restored vector environment.
    if len(history)!=n:raise RuntimeError(f'action history mismatch {len(history)} vs {n}')
    directory=run/'recovery'/f'step_{n:06d}'
    if directory.exists():return
    temp=run/'recovery'/f'.step_{n:06d}_{os.getpid()}.tmp';temp.mkdir(parents=True)
    model.save(str(temp/'model.zip'))
    np.save(temp/'actions.npy',np.asarray(history,dtype=np.int16))
    rng={'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state()}
    with (temp/'rng.pkl').open('wb') as f:pickle.dump(rng,f)
    info={'steps':n,'saved_after_ppo_update':True,'episodes_completed':len(outer.env.episode_rows),'schedule_next_index':outer.env.next_index,'hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in temp.iterdir() if p.is_file()},'created':time.time(),'restoration':'replay all saved actions through fresh identical scheduled vector environment; compare last observation then restore RNG'}
    (temp/'manifest.json').write_text(json.dumps(info,indent=2),encoding='utf-8');os.replace(temp,directory)
    pointer=run/'recovery/latest.tmp';pointer.write_text(directory.name,encoding='utf-8');os.replace(pointer,run/'recovery/latest.txt');outer.last_package=n
    print(f'[recovery-package] step={n} path={directory}',flush=True)
   self.callback._on_rollout_start=types.MethodType(lambda cb:save(cb),self.callback)
   self.callback._on_training_end=types.MethodType(lambda cb:save(cb,True),self.callback)
 m.TrainingCallback=RecoveryCallback
 return history

def resume(m,run,seed,verify_only=False,target_steps=100000,evaluate=True):
 import torch
 from sb3_contrib import MaskablePPO
 run=Path(run);latest=run/'recovery/latest.txt'
 package=run/'recovery'/latest.read_text(encoding='utf-8').strip();info=json.loads((package/'manifest.json').read_text())
 for filename,digest in info['hashes'].items():
  if hashlib.sha256((package/filename).read_bytes()).hexdigest()!=digest:raise RuntimeError('corrupt recovery file '+filename)
 if info['steps']>=100000:raise RuntimeError('training complete at saved boundary; use archived reporting checkpoint for evaluation')
 history=install(m,run);cfg,ec=m.make_run_config('HISTORICAL_WEATHER',seed,run)
 saved=json.loads((run/'training_config.json').read_text())
 for key,current in [('effective_ppo',cfg['ppo']),('reward',cfg['reward']),('action_grid',cfg['discrete_actions']),('action_safety',cfg['action_safety'])]:
  if saved[key]!=current:raise RuntimeError('resume contract mismatch '+key)
 env=m.ScheduledEpisodeEnv(cfg,ec,m.schedule_rows('HISTORICAL_WEATHER',m.MAX_SCHEDULE_EPISODES),'HISTORICAL_WEATHER',seed,f'HISTORICAL_WEATHER_ppo_seed_{seed}',m.RUNTIME_BOOTSTRAP_SEED)
 model=MaskablePPO.load(str(package/'model.zip'),env=env._gym_env,force_reset=False,device='cpu')
 torch.set_num_threads(1);vec=model.get_env();vec.seed(seed);obs=vec.reset();actions=np.load(package/'actions.npy')
 print(f'[resume-replay] actions={len(actions)}',flush=True)
 try:
  for j,action in enumerate(actions):
   obs,_,_,_=vec.step(np.asarray([action],dtype=np.int64))
   if (j+1)%10000==0:print(f'[resume-replay] {j+1}/{len(actions)}',flush=True)
  if not np.allclose(obs,model._last_obs,rtol=0,atol=1e-7):raise RuntimeError('reconstructed last observation mismatch; no learning performed')
  if env.next_index!=info['schedule_next_index']:raise RuntimeError('schedule cursor mismatch')
  if verify_only:return {'verified':True,'steps':info['steps'],'replayed_actions':len(actions),'observation_matches':True,'schedule_cursor_matches':True}
  with (package/'rng.pkl').open('rb') as f:rng=pickle.load(f)
  random.setstate(rng['python']);np.random.set_state(rng['numpy']);torch.set_rng_state(rng['torch'])
  cb=m.TrainingCallback(env,run,m.CHECKPOINT_STEPS,False);cb.flushed=len(env.episode_rows);cb.saved=[x for x in m.CHECKPOINT_STEPS if (run/'models'/f'checkpoint_{x}.zip').exists()];cb.last_package=info['steps']
  # Preserve only episode rows at/before the recovery cursor; archive interrupted tail.
  ep=run/'training_episode_summary.csv'
  if ep.exists():
   import pandas as pd
   data=pd.read_csv(ep);backup=run/f'training_episode_summary_before_resume_{int(time.time())}.csv';ep.rename(backup);data.iloc[:info['episodes_completed']].to_csv(ep,index=False)
  metrics=run/'training_metrics.csv'
  if metrics.exists():
   import pandas as pd
   data=pd.read_csv(metrics);backup=run/f'training_metrics_before_resume_{int(time.time())}.csv';metrics.rename(backup);data[data.timesteps<info['steps']].to_csv(metrics,index=False)
  note={'resume_package':str(package),'restored_steps':info['steps'],'observation_verified':True,'replay_actions':len(actions)}
  (run/f'resume_{int(time.time())}.json').write_text(json.dumps(note,indent=2),encoding='utf-8')
  model.learn(total_timesteps=target_steps-int(model.num_timesteps),reset_num_timesteps=False,callback=cb.callback,progress_bar=False);cb.flush_episodes()
  if cb.stop_for_memory:raise RuntimeError('memory stop on resumed training')
 finally:env.close()
 if evaluate:m.evaluate_one(run/'models/checkpoint_100000.zip','HISTORICAL_WEATHER',seed,'observed_weather')
 return {'run_status':'completed','ppo_seed':seed,'resumed_from_steps':info['steps'],'total_timesteps_actual':int(model.num_timesteps),'report_checkpoint':100000}
