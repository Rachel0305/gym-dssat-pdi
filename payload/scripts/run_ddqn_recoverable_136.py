"""SY seed 2 DDQN with episode-boundary full-state recovery packages."""
from pathlib import Path
import os, sys, json, time, threading, signal, gc, hashlib, traceback
import numpy as np
import pandas as pd
import torch
import psutil
import test_rain_timing_mechanism_129 as utils

ROOT=utils.ROOT
OUT=ROOT/'results/double_dqn_recoverable_136_20261028'
BUDGET=2016 if os.environ.get('DDQN136_SMOKE')=='1' else 100080
SEED=2

def train_impl(make,rollout,engine,runtime,ec,seed,algo,budget,folder,check_observation):
    from forecast_memory_pause_108 import MemoryPause
    from strict_double_dqn_132 import StrictDoubleDQN,technical_test
    from sb3_contrib.common.maskable.utils import get_action_masks
    assert algo=='ddqn' and seed==SEED and budget==BUDGET
    assert technical_test()['status']=='passed'
    utils.dump(folder/'double_dqn_unit_gate.json',technical_test())
    host=MemoryPause(OUT/'host_memory.json',folder/'pause_host.json')
    guest=MemoryPause(folder/'guest_memory.json',folder/'pause_guest.json')
    guest_stop=threading.Event()
    def sample_guest():
        while not guest_stop.is_set():
            utils.dump(folder/'guest_memory.json',dict(updated_unix=time.time(),available_bytes=psutil.virtual_memory().available,independent_monitor=True))
            guest_stop.wait(2)
    guest_thread=threading.Thread(target=sample_guest,daemon=True);guest_thread.start()
    start=time.time();peak=0;counter=0
    def resource():
        nonlocal peak
        host.checkpoint();guest.checkpoint();peak=max(peak,psutil.Process().memory_info().rss)
    runtime['seed']=seed
    operation=['none']
    def alarm_handler(signum,frame):
        details=dict(operation=operation[0],step=counter,year=getattr(env,'current_year',None),
                     stack=''.join(traceback.format_stack(frame)),time_unix=time.time())
        utils.dump(folder/'DSSAT_TIMEOUT_DIAGNOSTIC.json',details)
        raise TimeoutError(f'DSSAT {operation[0]} exceeded 180 seconds at step {counter}')
    signal.signal(signal.SIGALRM,alarm_handler)
    class Env(engine.base03222.RandomYearEnv):
        def _env_for(self,year):
            for y in list(self.envs):
                if y!=int(year):self.envs.pop(y).close();gc.collect()
            if year not in self.envs:self.envs[year]=make(year,f'train_{year}',False)
            return self.envs[year]
        def reset(self,*args,**kwargs):
            resource()
            operation[0]='reset'
            signal.alarm(180)
            try:return super().reset(*args,**kwargs)
            finally:signal.alarm(0);operation[0]='none'
        def step(self,action):
            nonlocal counter
            resource();mask=np.asarray(self.action_masks(),bool);assert mask[int(action)]
            check_observation(self.current_env,self.current_env.last_raw_enhanced_obs)
            operation[0]='step'
            signal.alarm(180)
            try:result=super().step(action)
            finally:signal.alarm(0);operation[0]='none'
            counter+=1
            if counter%144==0:utils.dump(folder/'training_progress.json',dict(steps=counter,budget=budget,algo=algo,seed=seed,rss_MiB=peak/1024**2))
            return result
    env=Env(runtime,ec,'SYA',list(range(2005,2014)),seed)
    model=StrictDoubleDQN(37,16,learning_rate=1e-4,gamma=float(runtime['ppo']['gamma']),buffer_size=10000,batch_size=64,net_arch=[64,64],total_timesteps=budget,exploration_final_eps=.05,exploration_fraction=.8,seed=seed)
    updates=[];last_package_step=0
    package=folder/'recovery_latest.pt'
    def save_package(step):
        payload=dict(schema=1,step=step,episode_boundary=True,
            online=model.online.state_dict(),target=model.target.state_dict(),optimizer=model.optimizer.state_dict(),
            optimizer_updates=model.optimizer_updates,target_updates=model.target_updates,
            model_rng=model.rng.bit_generator.state,env_rng=env.rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),replay={k:getattr(model.replay,k) for k in
            ('observations','next_observations','actions','rewards','dones','masks','next_masks','position','size')},
            reset_counts=dict(env.reset_counts),switch_log=list(env.switch_log),updates=updates)
        temp=folder/'recovery_writing.pt';torch.save(payload,temp)
        check=torch.load(temp,map_location='cpu',weights_only=False)
        assert check['step']==step and check['episode_boundary'] and check['replay']['size']==model.replay.size
        temp.replace(package)
        utils.dump(folder/'recovery_manifest.json',dict(step=step,episode_boundary=True,replay_size=model.replay.size,
            package_sha256=hashlib.sha256(package.read_bytes()).hexdigest()))
    try:
        if '--resume' in sys.argv:
            assert package.is_file()
            p=torch.load(package,map_location='cpu',weights_only=False)
            assert p['schema']==1 and p['episode_boundary'] and 0<p['step']<budget
            model.online.load_state_dict(p['online']);model.target.load_state_dict(p['target'])
            model.optimizer.load_state_dict(p['optimizer']);model.optimizer_updates=p['optimizer_updates'];model.target_updates=p['target_updates']
            for k,v in p['replay'].items():setattr(model.replay,k,v)
            model.rng.bit_generator.state=p['model_rng'];env.rng.bit_generator.state=p['env_rng']
            torch.set_rng_state(p['torch_rng']);env.reset_counts.update(p['reset_counts']);env.switch_log=list(p['switch_log'])
            updates=list(p['updates']);counter=int(p['step']);last_package_step=counter
            utils.dump(folder/'resume_provenance.json',dict(from_step=counter,package_sha256=hashlib.sha256(package.read_bytes()).hexdigest()))
        obs,_=env.reset()
        for step in range(counter,budget):
            mask=np.asarray(get_action_masks(env),bool);action=model.select_action(obs,mask,step)
            nxt,reward,term,trunc,_=env.step(action);done=term or trunc
            nxtmask=np.zeros(16,dtype=bool) if done else np.asarray(get_action_masks(env),bool)
            model.add_transition(observation=obs,action=action,reward=reward,next_observation=nxt,done=done,mask=mask,next_mask=nxtmask)
            if step+1>=288 and (step+1)%4==0:
                u=model.train_step();u['step']=step+1;updates.append(u)
            if (step+1)%288==0:model.sync_target()
            if done:
                if step+1-last_package_step>=(500 if budget==2016 else 1440) and step+1<budget:
                    save_package(step+1);last_package_step=step+1
                if step+1<budget:obs=env.reset()[0]
            else:obs=nxt
        assert counter==budget
        model.save(folder/'final_model.pt',budget)
        pd.DataFrame(updates).to_csv(folder/'optimization.csv',index=False)
        pd.DataFrame(env.switch_log).to_csv(folder/'training_year_sequence.csv',index=False)
    finally:
        signal.alarm(0);env.close();del env;gc.collect()
    results=[]
    for year in ([2014] if budget==2016 else range(2014,2024)):
        resource();_,r,_=rollout(year,f'eval_{year}',model=model);r.update(algo=algo,seed=seed,budget=budget)
        snap=folder/f'eval_{year}_snapshot/dssat';lines=(snap/'Summary.OUT').read_text().splitlines()
        h=next(x for x in lines if x.startswith('@'));last=next(x for x in reversed(lines) if x.strip() and x.lstrip()[0].isdigit())
        def val(k):end=h.index(k)+len(k);return float(last[end-5:end])
        assert abs(val('HWAM')-r['yield_kg_ha'])<=1 and val('IRCM')==r['I'] and val('NICM')==r['N'] and r['normal_termination']
        results.append(r);utils.dump(folder/f'eval_{year}_summary.json',r)
    guest_stop.set();guest_thread.join(timeout=3)
    utils.dump(folder/'result.json',dict(status='passed',algo=algo,seed=seed,budget=budget,evaluations=results,
        seconds=time.time()-start,peak_sampled_rss_MiB=peak/1024**2,optimizer_updates=len(updates)))

def worker():
    os.environ['SY_FORECAST_SEED']=str(SEED);os.environ.pop('SY_FORECAST_SMOKE',None)
    sys.path.insert(0,str(ROOT/'src'))
    source=ROOT/'scripts/run_sy_forecast_seed_extension_095.py'
    full=source.read_text().replace('assert SEED in range(1,8)','assert SEED in range(8)')
    code=full[full.index('def worker(stage):'):full.index("    if stage=='memory_probe':")]
    code+='    train_impl(make,rollout,engine,runtime,ec,SEED,ALGO,BUDGET,OUT,check_observation)\n'
    ns={'__file__':str(source),'__name__':'isolated136'};exec(compile(full,str(source),'exec'),ns)
    folder_name=('smoke' if BUDGET==2016 else ('seed2_resume01' if '--resume' in sys.argv else 'seed2'))
    ns.update(OUT=OUT/folder_name,BATCH=OUT,train_impl=train_impl,ALGO='ddqn',BUDGET=BUDGET)
    exec(compile(code,str(source),'exec'),ns);ns['worker']('pilot')

if __name__=='__main__':worker()
