"""Bounded real HL2K A/B: unchanged098 vs cooperative pauses; no formal launch."""
from pathlib import Path
import os,sys,json,subprocess,time,hashlib
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/hl_pause_equivalence_099_20261023'
if len(sys.argv)>1:
    mode=sys.argv[1];assert mode in ['control','paused']
    os.environ.update(FORECAST097_SITE='HL',FORECAST097_SEED='0',FORECAST097_SMOKE='1')
    source=ROOT/'scripts/run_four_site_forecast_098.py'
    text=source.read_text()
    text=text.replace("OUT=BATCH/SITE/('smoke_seed0' if SMOKE else f'seed{SEED}')",f"OUT=ROOT/'results/hl_pause_equivalence_099_20261023/{mode}'")
    insertion="""
    from forecast_memory_pause_099 import MemoryPause
    import threading
    def qa_memory(mib):
        temp=OUT/'telemetry.tmp';temp.write_text(json.dumps(dict(updated_unix=time.time(),available_bytes=mib*1024**2)));os.replace(temp,OUT/'telemetry.json')
    qa_memory(3000)
    pauser=MemoryPause(OUT/'telemetry.json',OUT/'pause_train.json',stable_seconds=.1,poll_seconds=.02)
"""
    text=text.replace('    counter=[0]',insertion+'\n    counter=[0]')
    if mode=='paused':
        text=text.replace('            assert self.model.num_timesteps<=ACTUAL',"""            if self.model.num_timesteps in [144,576,1008]:
                qa_memory(100)
                threading.Thread(target=lambda:(time.sleep(1.2),qa_memory(3000)),daemon=True).start()
                pauser.checkpoint(training_log.flush)
            assert self.model.num_timesteps<=ACTUAL""")
    target=OUT/mode;target.mkdir(exist_ok=False)
    (target/'executed_source.py.txt').write_text(text)
    namespace={'__file__':str(source),'__name__':'hl_pause_qa'}
    exec(compile(text,str(source),'exec'),namespace)
    namespace['worker']('train')
    sys.exit(0)

OUT.mkdir(exist_ok=False)
import psutil
for mode in ['control','paused']:
    with (OUT/f'{mode}.log').open('w') as log:
        child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),mode],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        start=time.monotonic()
        try:
            while child.poll() is None:
                try:tree=[psutil.Process(child.pid),*psutil.Process(child.pid).children(recursive=True)]
                except psutil.NoSuchProcess:tree=[]
                rss=0
                for p in tree:
                    try:rss+=p.memory_info().rss
                    except psutil.NoSuchProcess:pass
                assert rss<1024**3,'QA RSS exceeds1GiB'
                assert time.monotonic()-start<360,'QA wall time exceeds6min'
                time.sleep(1)
            assert child.returncode==0,f'{mode} failed; see log'
        finally:
            if child.poll() is None:
                import signal
                os.killpg(child.pid,signal.SIGKILL);child.wait()
import csv,torch
from sb3_contrib import MaskablePPO
def rows(mode,name):
    with (OUT/mode/name).open() as f:return list(csv.DictReader(f))
a=rows('control','training_steps.csv');b=rows('paused','training_steps.csv')
assert len(a)==len(b)==2016 and a==b,'Step trajectory changed'
assert rows('control','training_year_switch_log.csv')==rows('paused','training_year_switch_log.csv')
models=[MaskablePPO.load(str(OUT/mode/'forecast_seed0_final2016.zip'),device='cpu') for mode in ['control','paused']]
assert all(torch.equal(v,models[1].policy.state_dict()[k]) for k,v in models[0].policy.state_dict().items())
def same(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b
assert same(models[0].policy.optimizer.state_dict(),models[1].policy.optimizer.state_dict())
assert models[0].num_timesteps==models[1].num_timesteps==2016
assert models[0]._n_updates==models[1]._n_updates
result=dict(status='passed',real_HL_training_steps_per_arm=2016,step_rows_exact=True,year_sequence_exact=True,policy_tensors_exact=True,optimizer_state_exact=True,updates_equal=True,pause_record=json.loads((OUT/'paused/pause_train.json').read_text()),formal_training_launched=False,note='In-memory pause equivalence only. Does not certify disk recovery, production deadline integration or host memory relief.')
(OUT/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
