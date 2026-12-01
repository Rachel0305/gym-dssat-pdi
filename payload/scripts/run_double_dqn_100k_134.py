"""Frozen derivation of 132: fresh equal 100080-step runs and ten-year evaluation."""
from pathlib import Path
import os,sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/double_dqn_100k_134_20261028/attempt02'
if '--worker' in sys.argv and sys.argv[-4]=='ppo' and int(sys.argv[-2])==100080:
    # The user stopped new formal PPO training. The manager may still dispatch
    # these frozen job tags; record the skip and let DDQN jobs proceed.
    seed=int(sys.argv[-3]);tag=sys.argv[-1];folder=OUT/tag
    source_model=(ROOT/'results/sy_forecast_seed0_100k_091_20261022/forecast_seed0_final100080.zip'
                  if seed==0 else ROOT/f'results/sy_forecast_seeds1_7_095_20261022/seed{seed}/forecast_seed{seed}_final100080.zip')
    assert folder.is_dir() and source_model.is_file(),(folder,source_model)
    source_hash=hashlib.sha256(source_model.read_bytes()).hexdigest()
    record=dict(status='skipped_existing_ppo',algo='ppo',seed=seed,
                new_training_steps=0,source_model=str(source_model.relative_to(ROOT)),
                source_model_sha256=source_hash,source_model_steps=100080,
                reason='user requested stopping fresh PPO training')
    (folder/'result.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    sys.exit(0)
source=ROOT/'scripts/run_double_dqn_pilot_132.py';code=source.read_text()
assert "OUT=ROOT/'results/double_dqn_pilot_132_20261028/attempt02'" in code
code=code.replace("OUT=ROOT/'results/double_dqn_pilot_132_20261028/attempt02'","OUT=ROOT/'results/double_dqn_100k_134_20261028/attempt02'")
code=code.replace("'scripts/run_double_dqn_pilot_132.py','--worker'","'scripts/run_double_dqn_100k_134.py','--worker'")
code=code.replace("(algo,seed,10080,f'{algo}_seed{seed}')","(algo,seed,100080,f'{algo}_seed{seed}')")
code=code.replace("else [2014,2018,2023]","else list(range(2014,2024))")
needle="    def resource():\n"
monitor="""    guest_stop=threading.Event()
    def sample_guest():
        while not guest_stop.is_set():
            utils.dump(folder/'guest_memory.json',dict(updated_unix=time.time(),available_bytes=psutil.virtual_memory().available,independent_monitor=True))
            guest_stop.wait(2)
    utils.dump(folder/'guest_memory.json',dict(updated_unix=time.time(),available_bytes=psutil.virtual_memory().available))
    guest_thread=threading.Thread(target=sample_guest,daemon=True);guest_thread.start()
"""
assert code.count(needle)==1;code=code.replace(needle,monitor+needle)
code=code.replace("utils.dump(folder/'guest_memory.json',dict(updated_unix=time.time(),available_bytes=psutil.virtual_memory().available));host.checkpoint();guest.checkpoint();","host.checkpoint();guest.checkpoint();")
code=code.replace("                if (step+1)%288==0:model.sync_target()","                if (step+1)%288==0:model.sync_target()\n                if (step+1)%10080==0:model.save(folder/f'checkpoint_{step+1}.pt',step+1)")
needle="model.learn(total_timesteps=budget);assert model.num_timesteps==budget"
replacement="model.learn(total_timesteps=budget,callback=Checkpoint());assert model.num_timesteps==budget"
assert needle in code;code=code.replace(needle,replacement)
code=code.replace("    env=Env(runtime,ec,", "    class Checkpoint(BaseCallback):\n        def _on_step(self):\n            if self.model.num_timesteps%10080==0:self.model.save(folder/f'checkpoint_{self.model.num_timesteps}.zip')\n            return True\n    env=Env(runtime,ec,")
code=code.replace("    utils.dump(folder/'result.json',dict(status='passed'", "    guest_stop.set();guest_thread.join(timeout=3)\n    utils.dump(folder/'result.json',dict(status='passed'")
if '--worker' not in sys.argv:
    assert not OUT.exists(),'Refuse overwrite/retry existing experiment'
    # Runtime manager creates the directory. The exact executed derivation is preserved there afterwards by the worker.
else:
    tag=sys.argv[-1];folder=OUT/tag
    (folder/'executed_runner_134.py').write_text(code,encoding='utf-8')
ns={'__file__':str(Path(__file__).resolve()),'__name__':'__main__'}
exec(compile(code,str(source),'exec'),ns)
