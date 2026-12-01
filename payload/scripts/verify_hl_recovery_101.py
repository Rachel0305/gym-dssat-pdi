"""HL2K deterministic replay recovery experiment. No formal training."""
from pathlib import Path
import os,sys,json,time,subprocess,signal
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/hl_recovery_101_20261023'
if len(sys.argv)>1:
    mode=sys.argv[1];assert mode in ['interrupt','resume']
    os.environ.update(FORECAST097_SITE='HL',FORECAST097_SEED='0',FORECAST097_SMOKE='1')
    source=ROOT/'scripts/run_four_site_forecast_098.py';text=source.read_text()
    text=text.replace("OUT=BATCH/SITE/('smoke_seed0' if SMOKE else f'seed{SEED}')",f"OUT=ROOT/'results/hl_recovery_101_20261023/{mode}'")
    text=text.replace('    counter=[0]',"    from forecast_recovery_101 import save_bundle,restore_bundle\n    counter=[0]")
    text=text.replace('            return super().reset(*args,**kwargs)', '            self.replay_actions=[]\n            return super().reset(*args,**kwargs)')
    text=text.replace('            requested=int(np.asarray(action).item());assert mask[requested]', '            requested=int(np.asarray(action).item());assert mask[requested]\n            self.replay_actions.append(requested)')
    if mode=='interrupt':
        text=text.replace('        def _on_step(self):',"        def _on_rollout_start(self):\n            if self.model.num_timesteps==1008:\n                training_log.flush()\n                save_bundle(ROOT/'results/hl_recovery_101_20261023/bundle1008',self.model,env)\n                env.close()\n                os._exit(77)\n        def _on_step(self):")
    else:
        text=text.replace("model=MaskablePPO('MlpPolicy',env,verbose=0,seed=SEED,device='cpu',**engine.base03222.base.ppo_kwargs(runtime))", "model=restore_bundle(ROOT/'results/hl_recovery_101_20261023/bundle1008',env);counter[0]=model.num_timesteps")
        text=text.replace('model.learn(total_timesteps=REQUESTED,reset_num_timesteps=True,callback=SaveCallback())','model.learn(total_timesteps=ACTUAL-model.num_timesteps,reset_num_timesteps=False,callback=SaveCallback())')
    (OUT/mode).mkdir(exist_ok=False);(OUT/mode/'executed_source.py.txt').write_text(text)
    ns={'__file__':str(source),'__name__':'recovery100'};exec(compile(text,str(source),'exec'),ns)
    ns['worker']('train');sys.exit(0)
OUT.mkdir(exist_ok=False)
import psutil
for mode,expected in [('interrupt',77),('resume',0)]:
    with (OUT/f'{mode}.log').open('w') as log:
        p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),mode],stdout=log,stderr=subprocess.STDOUT,start_new_session=True);start=time.monotonic()
        try:
            while p.poll() is None:
                rss=0
                try:tree=[psutil.Process(p.pid),*psutil.Process(p.pid).children(recursive=True)]
                except psutil.NoSuchProcess:tree=[]
                for q in tree:
                    try:rss+=q.memory_info().rss
                    except psutil.NoSuchProcess:pass
                assert rss<1024**3 and time.monotonic()-start<360
                time.sleep(1)
            assert p.returncode==expected,(mode,p.returncode)
        finally:
            if p.poll() is None:os.killpg(p.pid,signal.SIGKILL);p.wait()
import csv,torch
from sb3_contrib import MaskablePPO
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
baseline=ROOT/'results/hl_pause_equivalence_099_20261023/control'
combined=rows(OUT/'interrupt/training_steps.csv')+rows(OUT/'resume/training_steps.csv')
assert len(combined)==2016 and combined==rows(baseline/'training_steps.csv'),'Restored trajectory changed'
models=[MaskablePPO.load(str(p),device='cpu') for p in [baseline/'forecast_seed0_final2016.zip',OUT/'resume/forecast_seed0_final2016.zip']]
def same(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b
assert same(models[0].policy.state_dict(),models[1].policy.state_dict()),'Policy mismatch'
assert same(models[0].policy.optimizer.state_dict(),models[1].policy.optimizer.state_dict()),'Optimizer mismatch'
assert models[0]._n_updates==models[1]._n_updates
result=dict(status='passed',fault_exit_code=77,recovered_step=1008,final_steps=2016,all_step_rows_exact=True,policy_exact=True,optimizer_exact=True,formal_training_launched=False,scope='HL seed0 only; episode action replay rebuilds DSSAT; other sites and production integration still require gates.')
(OUT/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
