"""User-facing Windows launcher: edit JSON and input directories, then run."""
from pathlib import Path
import argparse, ctypes, hashlib, json, os, shutil, subprocess, sys, time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from train_weather_ppo_20261104 import write, digest


def inside(value):
    p=(ROOT/value).resolve()
    if not p.is_relative_to(ROOT):raise ValueError(f'Path must remain inside project: {p}')
    return p


class MemoryStatus(ctypes.Structure):
    _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),*[(n,ctypes.c_ulonglong) for n in ['total','available','total_page','available_page','total_virtual','available_virtual','extended']]]


def telemetry(batch):
    if os.name=='nt':
        m=MemoryStatus();m.length=ctypes.sizeof(m)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):raise ctypes.WinError()
        available=m.available
    else:
        import psutil
        available=psutil.virtual_memory().available
    try:
        write(batch/'host_memory.json',dict(updated_unix=time.time(),available_bytes=available,pid=os.getpid()))
    except PermissionError:
        now=time.monotonic()
        if now-getattr(telemetry,'last_warning',-60)>=60:
            print('Memory telemetry file is temporarily locked; retrying on next sample. Stale telemetry will pause the worker safely.',flush=True)
            telemetry.last_warning=now
    return available


def prepare(user_path,run_name=None,resume=False):
    user_path=inside(user_path);user=json.loads(user_path.read_text(encoding='utf-8-sig'))
    name=run_name or user['experiment_name']
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in name):
        raise ValueError('experiment_name/run-name must contain letters, digits, underscores or hyphens')
    batch=inside(user['output_dir'])/name
    frozen=batch/'effective_plan.json'
    if frozen.exists():
        saved=json.loads((batch/'user_config.json').read_text())
        if not resume and saved!=user:raise ValueError('Config changed: set a new experiment_name or --run-name')
        if not resume:
            for item in json.loads((batch/'source_inputs.json').read_text()):
                if digest(ROOT/item['source'])!=item['sha256']:
                    raise ValueError('Source input changed: choose a new experiment_name; existing results are frozen')
        return user,batch,json.loads(frozen.read_text())
    if resume:raise FileNotFoundError(f'No frozen experiment to resume: {batch}')
    # Validate all inputs and parameters before writing any experiment files.
    ppo=user['ppo']
    assert 0<=float(ppo['gamma'])<=1 and 0<=float(ppo['gae_lambda'])<=1
    assert float(ppo['learning_rate'])>0 and int(ppo['n_steps'])>=2
    assert 1<int(ppo['batch_size'])<=int(ppo['n_steps'])
    assert int(ppo['n_epochs'])>0
    if int(ppo['n_steps'])%int(ppo['batch_size']):print('Note: n_steps is not divisible by batch_size; final minibatch is smaller.')
    for site,spec in user['sites'].items():
        source=inside(spec['input_dir'])
        for file in [spec['template_file'],'SOIL.SOL','MZCER048.CUL']:
            if not (source/file).is_file():raise FileNotFoundError(source/file)
    batch.mkdir(parents=True,exist_ok=False)
    specs={};manifest=[]
    for site,spec in user['sites'].items():
        source=inside(spec['input_dir']);target=batch/'inputs'/site
        target.mkdir(parents=True)
        for f in source.iterdir():
            if f.is_file():shutil.copy2(f,target/f.name)
        for f in source.iterdir():
            if f.is_file():manifest.append(dict(source=f.relative_to(ROOT).as_posix(),snapshot=(target/f.relative_to(source)).relative_to(ROOT).as_posix(),sha256=digest(f)))
        specs[site]=dict(station=spec['station'],input_profile=spec['input_profile'],
            input_root=(batch/'inputs').relative_to(ROOT).as_posix(),train_years=spec['train_years'],
            base_observation_dim=spec['base_observation_dim'],source_mzx=(target/spec['template_file']).relative_to(ROOT).as_posix(),
            source_mzx_sha256=digest(target/spec['template_file']))
    plan=dict(output_root=batch.relative_to(ROOT).as_posix(),site_order=user['site_order'],arms=['joint'],seeds=user['seeds'],
        formal_steps=user['total_timesteps'],smoke_steps=user['smoke_timesteps'],checkpoint_interval=user['recovery_interval'],
        cpu_threads=1,ppo=user['ppo'],sites=specs,augmentation=user['weather_augmentation'],memory=user['memory'],forecast=user['forecast'])
    plan['validation_years']=user.get('validation_years',list(range(2014,2024)))
    write(batch/'user_config.json',user);write(frozen,plan);write(batch/'source_inputs.json',manifest)
    code={}
    for path in [ROOT/'scripts'/n for n in ['weather_ppo.py','train_weather_ppo_20261104.py','weather_ppo_adapter_20261104.py','verify_weather_ppo_recovery_20261104.py']]:
        dest=batch/'code'/path.name;dest.parent.mkdir(exist_ok=True);shutil.copy2(path,dest);code[path.relative_to(ROOT).as_posix()]=digest(path)
    write(batch/'source_code.json',code)
    return user,batch,plan


def main():
    p=argparse.ArgumentParser(description='Joint weather augmentation + perfect forecasts + PPO. No automatic background job.')
    p.add_argument('--config',default='configs/weather_ppo_manual.json')
    p.add_argument('--site',default='all',choices=['all','SY','HL','LC','FQ','YC'])
    p.add_argument('--seed',type=int)
    p.add_argument('--mode',default='smoke',choices=['prepare','smoke','train','resume','evaluate'])
    p.add_argument('--run-name')
    args=p.parse_args()
    user,batch,plan=prepare(args.config,args.run_name,args.mode in ['resume','evaluate'])
    plan_path=(batch/'effective_plan.json').relative_to(ROOT).as_posix()
    logs=batch/'logs';logs.mkdir(exist_ok=True)
    sites=plan['site_order'] if args.site=='all' else [args.site]
    seeds=plan['seeds'] if args.seed is None else [args.seed]
    print(f'Experiment: {batch}\nMethod: joint augmentation + matching perfect rolling7d forecast',flush=True)
    if args.mode=='prepare':return
    status=batch/'manual_status.json'
    def run(arguments,label):
        last_message=-30
        while True:
            available=telemetry(batch)
            required=plan['memory']['minimum_host_mib']
            if available>=required*1024**2:break
            write(status,dict(status='waiting_for_memory',stage=label))
            if time.monotonic()-last_message>=30:
                print(f'Waiting for host RAM: available {available/1024**2:.0f} MiB, required {required} MiB; stage={label}. Ctrl+C cancels.',flush=True)
                last_message=time.monotonic()
            time.sleep(5)
        command=['docker','exec','-w','/workspace',user['container'],user['container_python'],*arguments]
        log=logs/f'{label}_{time.time_ns()}.log'
        with log.open('x') as f:
            child=subprocess.Popen(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
            try:
                while child.poll() is None:
                    available=telemetry(batch)
                    write(status,dict(status='running',stage=label,launcher_pid=child.pid,available_host_mib=available/1024**2,log=log.relative_to(ROOT).as_posix()))
                    time.sleep(3)
                if child.returncode:
                    write(status,dict(status='failed',stage=label,returncode=child.returncode,log=log.relative_to(ROOT).as_posix()))
                    raise RuntimeError(f'{label} failed. See {log}')
            except BaseException as error:
                (batch/'STOP_REQUESTED').touch(exist_ok=True)
                print('Stop requested. Waiting up to 30s for a rollout-boundary recovery bundle.',flush=True)
                deadline=time.time()+30
                while child.poll() is None and time.time()<deadline:
                    telemetry(batch);time.sleep(1)
                if child.poll() is None:
                    # Identify only this run's worker by exact frozen config argument.
                    code="import psutil,os; found=[p for p in psutil.process_iter(['pid','cmdline']) if p.pid!=os.getpid() and 'scripts/train_weather_ppo_20261104.py' in (p.info['cmdline'] or []) and "+repr(plan_path)+" in (p.info['cmdline'] or [])]; owned={}; [(owned.update({q.pid:q for q in p.children(recursive=True)}),owned.update({p.pid:p})) for p in found]; [p.terminate() for p in owned.values() if p.is_running()]; _,alive=psutil.wait_procs(list(owned.values()),timeout=5); [p.kill() for p in alive]"
                    subprocess.run(['docker','exec',user['container'],user['container_python'],'-c',code],check=True)
                write(status,dict(status='stopped_by_user' if isinstance(error,KeyboardInterrupt) else 'launcher_error_worker_stopped',stage=label,log=str(log),error=repr(error)))
                raise
    for site in sites:
        for seed in seeds:
            base=batch/'runs'/site/'joint'/f'seed{seed}'
            common=['scripts/train_weather_ppo_20261104.py','--config',plan_path,'--site',site,'--arm','joint','--seed',str(seed)]
            def finished(phase):
                path=base/phase/'result.json'
                return path.exists() and json.loads(path.read_text()).get('status')=='completed'
            if args.mode not in ['resume','evaluate']:
                if not finished('smoke'):run([*common,'--phase','smoke'],f'{site}_seed{seed}_smoke')
                if not (base/'recovery_equivalence.json').exists():
                    if not (base/'recovery_test/latest_recovery.json').exists():
                        run([*common,'--phase','recovery_test','--stop-after',str(plan['ppo']['n_steps'])],f'{site}_seed{seed}_interrupt')
                    if not finished('recovery_test'):
                        run([*common,'--phase','recovery_test','--resume'],f'{site}_seed{seed}_restore')
                    run(['scripts/verify_weather_ppo_recovery_20261104.py','/workspace/'+base.relative_to(ROOT).as_posix()],f'{site}_seed{seed}_verify')
            if args.mode in ['train','resume'] and not finished('formal'):
                gate=json.loads((base/'recovery_equivalence.json').read_text());assert gate['status']=='passed'
                extra=['--resume'] if args.mode=='resume' else []
                run([*common,'--phase','formal',*extra],f'{site}_seed{seed}_100k')
            if args.mode in ['train','resume','evaluate'] and not (base/'formal/evaluation/result.json').exists():
                run([*common,'--phase','formal','--evaluate'],f'{site}_seed{seed}_evaluate')
    write(status,dict(status='completed',mode=args.mode,sites=sites,seeds=seeds))
    print('Requested work completed.',flush=True)


if __name__=='__main__':main()
